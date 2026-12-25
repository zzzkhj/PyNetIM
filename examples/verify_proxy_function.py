"""
Verify the accuracy of the proxy function vs MC simulation

Compares:
1. Influence computed by the proxy function
2. Influence computed by MC simulation
3. Performance of greedy algorithm vs RL algorithms
"""

from pynetim import IMGraph
from pynetim.algorithms.reinforcement_learning import CoreQAlgorithm, TCQAlgorithm
from pynetim.algorithms.population import SADPEAAlgorithm
from pynetim.diffusion_model import IndependentCascadeModel
from pynetim.utils import generate_er_graph


def compare_proxy_vs_mc():
    """Compare influence estimates from the proxy function and MC simulation"""
    print("=" * 70)
    print("Proxy Function vs MC Simulation Comparison")
    print("=" * 70)
    
    graph = generate_er_graph(n=100, p=0.1, random_seed=42)
    print(f"\nGraph information: {graph.num_nodes} nodes, {graph.num_edges} edges")
    
    algo = CoreQAlgorithm(graph, n_candidates=30, episodes=50, random_seed=42)
    seeds = algo.run(k=5)
    
    print(f"\nSeed nodes: {seeds}")
    
    # Influence computed by the proxy function
    proxy_sigma = algo._compute_sigma(seeds)
    print(f"\nInfluence estimated by the proxy function: {proxy_sigma:.2f}")
    
    # Influence computed by MC simulation
    mc_rounds_list = [100, 500, 1000, 5000]
    print("\nMC simulation results:")
    for mc_rounds in mc_rounds_list:
        model = IndependentCascadeModel(graph, seeds)
        mc_sigma = model.run_monte_carlo_diffusion(mc_rounds=mc_rounds)
        error = abs(mc_sigma - proxy_sigma) / mc_sigma * 100
        print(f"  mc_rounds={mc_rounds:5d}: {mc_sigma:.2f} (error: {error:.1f}%)")
    
    return proxy_sigma


def compare_greedy_vs_rl():
    """Compare the performance of the greedy algorithm and RL algorithms"""
    print("\n" + "=" * 70)
    print("Greedy vs RL Comparison")
    print("=" * 70)
    
    graph = generate_er_graph(n=100, p=0.1, random_seed=42)
    k = 5
    mc_rounds = 1000
    
    print(f"\nGraph information: {graph.num_nodes} nodes, {graph.num_edges} edges")
    print(f"Seed count k={k}, MC simulation rounds={mc_rounds}")
    
    results = {}
    
    # 1. CoreQ (RL)
    print("\n1. CoreQAlgorithm (RL)...")
    algo = CoreQAlgorithm(graph, n_candidates=30, episodes=100, random_seed=42)
    seeds_coreq = algo.run(k=k)
    model = IndependentCascadeModel(graph, seeds_coreq)
    sigma_coreq = model.run_monte_carlo_diffusion(mc_rounds=mc_rounds)
    results['CoreQ'] = {'seeds': seeds_coreq, 'sigma': sigma_coreq}
    print(f"   Seeds: {seeds_coreq}")
    print(f"   Influence: {sigma_coreq:.2f}")
    
    # 2. TCQ (RL)
    print("\n2. TCQAlgorithm (RL)...")
    algo = TCQAlgorithm(graph, n_candidates=30, episodes=100, random_seed=42)
    seeds_tcq = algo.run(k=k)
    model = IndependentCascadeModel(graph, seeds_tcq)
    sigma_tcq = model.run_monte_carlo_diffusion(mc_rounds=mc_rounds)
    results['TCQ'] = {'seeds': seeds_tcq, 'sigma': sigma_tcq}
    print(f"   Seeds: {seeds_tcq}")
    print(f"   Influence: {sigma_tcq:.2f}")
    
    # 3. SADPEA (evolutionary algorithm)
    print("\n3. SADPEAAlgorithm (evolutionary algorithm)...")
    algo = SADPEAAlgorithm(graph, pop_size=20, max_iter=30, random_seed=42)
    seeds_sadpea = algo.run(k=k)
    model = IndependentCascadeModel(graph, seeds_sadpea)
    sigma_sadpea = model.run_monte_carlo_diffusion(mc_rounds=mc_rounds)
    results['SADPEA'] = {'seeds': seeds_sadpea, 'sigma': sigma_sadpea}
    print(f"   Seeds: {seeds_sadpea}")
    print(f"   Influence: {sigma_sadpea:.2f}")
    
    # 4. Simple greedy (based on the proxy function)
    print("\n4. Simple greedy (based on the proxy function)...")
    algo_temp = CoreQAlgorithm(graph, n_candidates=graph.num_nodes, episodes=1, random_seed=42)
    algo_temp._k_core = algo_temp._compute_k_core()
    
    selected = set()
    for _ in range(k):
        best_node = None
        best_sigma = -1
        for node in range(graph.num_nodes):
            if node not in selected:
                sigma = algo_temp._compute_sigma(selected | {node})
                if sigma > best_sigma:
                    best_sigma = sigma
                    best_node = node
        selected.add(best_node)
    
    seeds_greedy = selected
    model = IndependentCascadeModel(graph, seeds_greedy)
    sigma_greedy = model.run_monte_carlo_diffusion(mc_rounds=mc_rounds)
    results['Greedy'] = {'seeds': seeds_greedy, 'sigma': sigma_greedy}
    print(f"   Seeds: {seeds_greedy}")
    print(f"   Influence: {sigma_greedy:.2f}")
    
    # 5. Random selection
    print("\n5. Random selection...")
    import random
    random.seed(42)
    seeds_random = set(random.sample(range(graph.num_nodes), k))
    model = IndependentCascadeModel(graph, seeds_random)
    sigma_random = model.run_monte_carlo_diffusion(mc_rounds=mc_rounds)
    results['Random'] = {'seeds': seeds_random, 'sigma': sigma_random}
    print(f"   Seeds: {seeds_random}")
    print(f"   Influence: {sigma_random:.2f}")
    
    # Rank results
    print("\n" + "=" * 70)
    print("Result ranking (by MC simulation influence)")
    print("=" * 70)
    sorted_results = sorted(results.items(), key=lambda x: x[1]['sigma'], reverse=True)
    for rank, (name, data) in enumerate(sorted_results, 1):
        print(f"{rank}. {name:10s}: {data['sigma']:.2f}")
    
    return results


def test_candidate_set_limitation():
    """Test the effect of candidate set size limits"""
    print("\n" + "=" * 70)
    print("Effect of Candidate Set Size on Results")
    print("=" * 70)
    
    graph = generate_er_graph(n=100, p=0.1, random_seed=42)
    k = 5
    mc_rounds = 1000
    
    print(f"\nGraph information: {graph.num_nodes} nodes, {graph.num_edges} edges")
    
    candidate_sizes = [10, 20, 30, 50, 100]
    
    print("\nCandidate set size vs influence:")
    print("-" * 40)
    for n_cand in candidate_sizes:
        algo = CoreQAlgorithm(graph, n_candidates=n_cand, episodes=100, random_seed=42)
        seeds = algo.run(k=k)
        model = IndependentCascadeModel(graph, seeds)
        sigma = model.run_monte_carlo_diffusion(mc_rounds=mc_rounds)
        print(f"  n_candidates={n_cand:3d}: σ={sigma:.2f}, seeds={seeds}")


if __name__ == "__main__":
    compare_proxy_vs_mc()
    compare_greedy_vs_rl()
    test_candidate_set_limitation()
    
    print("\n" + "=" * 70)
    print("Experiment complete!")
    print("=" * 70)
