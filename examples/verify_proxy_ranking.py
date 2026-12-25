"""
Verify the validity of the proxy function's relative ranking

Test scenarios:
1. Different network structures (ER, BA, WS)
2. Different seed counts
3. Correlation between proxy function ranking vs MC simulation ranking
"""

import random
from typing import List, Set, Tuple

import numpy as np
from scipy import stats

from pynetim import IMGraph
from pynetim.algorithms.reinforcement_learning import CoreQAlgorithm
from pynetim.diffusion_model import IndependentCascadeModel
from pynetim.utils import generate_er_graph, generate_ba_graph, generate_ws_graph


def compute_proxy_sigma(algo: CoreQAlgorithm, seed_set: Set[int]) -> float:
    """Compute influence using the proxy function"""
    return algo._compute_sigma(seed_set)


def compute_mc_sigma(graph: IMGraph, seed_set: Set[int], mc_rounds: int = 1000) -> float:
    """Compute influence using MC simulation"""
    model = IndependentCascadeModel(graph, seed_set)
    return model.run_monte_carlo_diffusion(mc_rounds=mc_rounds)


def test_single_node_selection(graph: IMGraph, n_test_nodes: int = 20) -> Tuple[float, float]:
    """Test ranking correlation for single-node selection
    
    Returns:
        spearman_corr: Spearman correlation coefficient
        kendall_corr: Kendall correlation coefficient
    """
    algo = CoreQAlgorithm(graph, n_candidates=graph.num_nodes, episodes=1, random_seed=42)
    algo._k_core = algo._compute_k_core()
    
    nodes = random.sample(range(graph.num_nodes), min(n_test_nodes, graph.num_nodes))
    
    proxy_scores = []
    mc_scores = []
    
    for node in nodes:
        proxy_sigma = compute_proxy_sigma(algo, {node})
        mc_sigma = compute_mc_sigma(graph, {node}, mc_rounds=500)
        proxy_scores.append(proxy_sigma)
        mc_scores.append(mc_sigma)
    
    spearman_corr, _ = stats.spearmanr(proxy_scores, mc_scores)
    kendall_corr, _ = stats.kendalltau(proxy_scores, mc_scores)
    
    return spearman_corr, kendall_corr


def test_seed_set_comparison(graph: IMGraph, k: int = 3, n_sets: int = 20) -> Tuple[float, float]:
    """Test ranking correlation for seed sets
    
    Returns:
        spearman_corr: Spearman correlation coefficient
        kendall_corr: Kendall correlation coefficient
    """
    algo = CoreQAlgorithm(graph, n_candidates=graph.num_nodes, episodes=1, random_seed=42)
    algo._k_core = algo._compute_k_core()
    
    seed_sets = []
    for _ in range(n_sets):
        seed_set = set(random.sample(range(graph.num_nodes), k))
        seed_sets.append(seed_set)
    
    proxy_scores = []
    mc_scores = []
    
    for seed_set in seed_sets:
        proxy_sigma = compute_proxy_sigma(algo, seed_set)
        mc_sigma = compute_mc_sigma(graph, seed_set, mc_rounds=500)
        proxy_scores.append(proxy_sigma)
        mc_scores.append(mc_sigma)
    
    spearman_corr, _ = stats.spearmanr(proxy_scores, mc_scores)
    kendall_corr, _ = stats.kendalltau(proxy_scores, mc_scores)
    
    return spearman_corr, kendall_corr


def test_different_networks():
    """Test ranking correlation under different network structures"""
    print("=" * 70)
    print("Validity of proxy function ranking under different network structures")
    print("=" * 70)
    
    n = 100
    random.seed(42)
    np.random.seed(42)
    
    networks = {
        'ER (Sparse)': generate_er_graph(n=n, p=0.05, random_seed=42),
        'ER (Medium)': generate_er_graph(n=n, p=0.1, random_seed=42),
        'ER (Dense)': generate_er_graph(n=n, p=0.2, random_seed=42),
        'BA (Scale-free)': generate_ba_graph(n=n, m=3, random_seed=42),
        'WS (Small-world)': generate_ws_graph(n=n, k=4, beta=0.3, random_seed=42),
    }
    
    print("\nSingle-node selection test (n_test_nodes=20):")
    print("-" * 70)
    print(f"{'Network':<15} {'Nodes':>8} {'Edges':>8} {'Spearman':>12} {'Kendall':>12} {'Validity':>10}")
    print("-" * 70)
    
    for name, graph in networks.items():
        spearman, kendall = test_single_node_selection(graph, n_test_nodes=20)
        validity = "✅ Valid" if spearman > 0.5 else "❌ Invalid"
        print(f"{name:<15} {graph.num_nodes:>8} {graph.num_edges:>8} {spearman:>12.3f} {kendall:>12.3f} {validity:>10}")
    
    return networks


def test_different_seed_sizes(networks: dict):
    """Test ranking correlation under different seed counts"""
    print("\n" + "=" * 70)
    print("Validity of proxy function ranking under different seed counts")
    print("=" * 70)
    
    graph = networks['ER (Medium)']
    seed_sizes = [1, 2, 3, 5, 10]
    
    print(f"\nNetwork: ER (Medium), {graph.num_nodes} nodes, {graph.num_edges} edges")
    print("-" * 70)
    print(f"{'Seed count k':<12} {'Spearman':>12} {'Kendall':>12} {'Validity':>10}")
    print("-" * 70)
    
    for k in seed_sizes:
        spearman, kendall = test_seed_set_comparison(graph, k=k, n_sets=20)
        validity = "✅ Valid" if spearman > 0.5 else "❌ Invalid"
        print(f"{k:<12} {spearman:>12.3f} {kendall:>12.3f} {validity:>10}")


def test_edge_cases():
    """Test edge cases"""
    print("\n" + "=" * 70)
    print("Edge case tests")
    print("=" * 70)
    
    print("\n1. Extremely sparse network (p=0.02):")
    graph = generate_er_graph(n=100, p=0.02, random_seed=42)
    print(f"   Nodes: {graph.num_nodes}, Edges: {graph.num_edges}")
    spearman, kendall = test_single_node_selection(graph, n_test_nodes=20)
    print(f"   Spearman: {spearman:.3f}, Kendall: {kendall:.3f}")
    
    print("\n2. Extremely dense network (p=0.3):")
    graph = generate_er_graph(n=100, p=0.3, random_seed=42)
    print(f"   Nodes: {graph.num_nodes}, Edges: {graph.num_edges}")
    spearman, kendall = test_single_node_selection(graph, n_test_nodes=20)
    print(f"   Spearman: {spearman:.3f}, Kendall: {kendall:.3f}")
    
    print("\n3. Small-scale network (n=30):")
    graph = generate_er_graph(n=30, p=0.1, random_seed=42)
    print(f"   Nodes: {graph.num_nodes}, Edges: {graph.num_edges}")
    spearman, kendall = test_single_node_selection(graph, n_test_nodes=15)
    print(f"   Spearman: {spearman:.3f}, Kendall: {kendall:.3f}")
    
    print("\n4. Large-scale network (n=500):")
    graph = generate_er_graph(n=500, p=0.01, random_seed=42)
    print(f"   Nodes: {graph.num_nodes}, Edges: {graph.num_edges}")
    spearman, kendall = test_single_node_selection(graph, n_test_nodes=30)
    print(f"   Spearman: {spearman:.3f}, Kendall: {kendall:.3f}")


def test_ranking_inversion():
    """Test ranking inversion cases"""
    print("\n" + "=" * 70)
    print("Ranking inversion analysis")
    print("=" * 70)
    
    graph = generate_er_graph(n=100, p=0.1, random_seed=42)
    algo = CoreQAlgorithm(graph, n_candidates=graph.num_nodes, episodes=1, random_seed=42)
    algo._k_core = algo._compute_k_core()
    
    nodes = random.sample(range(graph.num_nodes), 30)
    
    results = []
    for node in nodes:
        proxy_sigma = compute_proxy_sigma(algo, {node})
        mc_sigma = compute_mc_sigma(graph, {node}, mc_rounds=1000)
        results.append((node, proxy_sigma, mc_sigma))
    
    results_by_proxy = sorted(results, key=lambda x: x[1], reverse=True)
    results_by_mc = sorted(results, key=lambda x: x[2], reverse=True)
    
    proxy_top5 = set(x[0] for x in results_by_proxy[:5])
    mc_top5 = set(x[0] for x in results_by_mc[:5])
    
    overlap = len(proxy_top5 & mc_top5)
    
    print(f"\nProxy function Top-5: {proxy_top5}")
    print(f"MC simulation Top-5:  {mc_top5}")
    print(f"Overlapping nodes: {overlap}/5")
    
    if overlap >= 3:
        print("✅ Rankings largely consistent")
    else:
        print("❌ Rankings differ significantly")
    
    print("\nDetailed comparison (sorted by proxy function):")
    print("-" * 50)
    print(f"{'Rank':<6} {'Node':<6} {'Proxy Value':<12} {'MC Value':<12} {'MC Rank':<8}")
    print("-" * 50)
    
    mc_ranking = {x[0]: i+1 for i, x in enumerate(results_by_mc)}
    for i, (node, proxy, mc) in enumerate(results_by_proxy[:10]):
        mc_rank = mc_ranking[node]
        print(f"{i+1:<6} {node:<6} {proxy:<12.2f} {mc:<12.2f} {mc_rank:<8}")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    
    networks = test_different_networks()
    test_different_seed_sizes(networks)
    test_edge_cases()
    test_ranking_inversion()
    
    print("\n" + "=" * 70)
    print("Conclusion")
    print("=" * 70)
    print("""
Criteria for judging the validity of proxy function ranking:
- Spearman > 0.5: ranking is generally valid
- Spearman > 0.7: ranking is highly consistent
- Spearman < 0.5: ranking is unreliable

Note: The proxy function only considers one-hop influence and ignores cascade effects.
It may be more accurate on sparse networks, while cascade effects matter more on dense networks.
""")
