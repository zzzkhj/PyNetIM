"""
Example usage of the RLSetGWOAlgorithm

Demonstrates how to use the reinforcement learning based grey wolf optimizer
for influence maximization.

References:
    Roayaei, M. Using Reinforcement Learning to Boost Grey Wolf Optimizer for 
    Influence Maximization in Social Networks. SN COMPUT. SCI. 7, 184 (2026).
    https://doi.org/10.1007/s42979-026-04770-7
"""

from pynetim import IMGraph
from pynetim.algorithms.population import RLSetGWOAlgorithm
from pynetim.diffusion_model import IndependentCascadeModel

def basic_usage():
    """Basic usage example."""
    print("=" * 60)
    print("RLSetGWOAlgorithm basic usage example")
    print("=" * 60)
    
    edges = [
        (0, 1, 0.3), (0, 2, 0.4),
        (1, 2, 0.5), (1, 3, 0.2),
        (2, 3, 0.6), (2, 4, 0.3),
        (3, 4, 0.4), (3, 5, 0.5),
        (4, 5, 0.3)
    ]
    
    graph = IMGraph(edges)
    
    print(f"Graph information: {graph.num_nodes} nodes, {graph.num_edges} edges")
    
    algo = RLSetGWOAlgorithm(
        graph,
        pop_size=10,
        max_iter=20,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        gamma=0.95,
        learning_rate=0.001,
        convergence_limit=10,
        mc_rounds=100,
        diffusion_model='IC'
    )
    
    print("\nStarting RLSetGWOAlgorithm...")
    seeds = algo.run(k=3)
    
    print(f"\nSelected seed nodes: {seeds}")
    
    model = IndependentCascadeModel(graph, seeds)
    spread = model.run_monte_carlo_diffusion(mc_rounds=1000)
    print(f"Estimated influence spread: {spread:.2f}")
    
    return seeds


def advanced_usage():
    """Advanced usage example."""
    print("\n" + "=" * 60)
    print("RLSetGWOAlgorithm advanced usage example")
    print("=" * 60)
    
    import networkx as nx
    
    G = nx.karate_club_graph()
    edges = [(u, v, 0.3) for u, v in G.edges()]
    
    graph = IMGraph(edges)
    
    print(f"Zachary Karate Club graph: {graph.num_nodes} nodes, {graph.num_edges} edges")
    
    algo = RLSetGWOAlgorithm(
        graph,
        pop_size=15,
        max_iter=30,
        epsilon=1.0,
        epsilon_decay=0.99,
        convergence_limit=15,
        mc_rounds=100,
        diffusion_model='IC',
        device='cpu'
    )
    
    print("\nRunning RLSetGWOAlgorithm...")
    seeds = algo.run(k=5)
    
    print(f"\nSelected seed nodes: {seeds}")
    
    model = IndependentCascadeModel(graph, seeds)
    spread = model.run_monte_carlo_diffusion(mc_rounds=1000)
    print(f"Estimated influence spread: {spread:.2f}")
    
    print(f"\nAlgorithm parameters:")
    print(f"  - Population size: {algo.pop_size}")
    print(f"  - Max iterations: {algo.max_iter}")
    print(f"  - Final exploration rate: {algo.epsilon:.4f}")
    print(f"  - Best score: {algo.leader_scores[0]:.2f}")
    
    return seeds


def compare_with_traditional():
    """Comparison with traditional algorithms."""
    print("\n" + "=" * 60)
    print("RLSetGWOAlgorithm vs traditional algorithms comparison")
    print("=" * 60)
    
    from pynetim.algorithms.heuristic import DegreeDiscountAlgorithm
    
    import networkx as nx
    G = nx.karate_club_graph()
    edges = [(u, v, 0.3) for u, v in G.edges()]
    graph = IMGraph(edges)
    
    k = 5
    
    print("\nRunning Degree Discount algorithm...")
    dd_algo = DegreeDiscountAlgorithm(graph, diffusion_model='IC')
    dd_seeds = dd_algo.run(k)
    dd_model = IndependentCascadeModel(graph, dd_seeds)
    dd_spread = dd_model.run_monte_carlo_diffusion(mc_rounds=1000)
    
    print("Running RLSetGWOAlgorithm...")
    rlsetgwo_algo = RLSetGWOAlgorithm(
        graph, 
        pop_size=10, 
        max_iter=20,
        mc_rounds=100,
        diffusion_model='IC'
    )
    rlsetgwo_seeds = rlsetgwo_algo.run(k)
    rlsetgwo_model = IndependentCascadeModel(graph, rlsetgwo_seeds)
    rlsetgwo_spread = rlsetgwo_model.run_monte_carlo_diffusion(mc_rounds=1000)
    
    print("\nResult comparison:")
    print(f"  Degree Discount:")
    print(f"    - Seed nodes: {dd_seeds}")
    print(f"    - Influence spread: {dd_spread:.2f}")
    print(f"  RLSetGWOAlgorithm:")
    print(f"    - Seed nodes: {rlsetgwo_seeds}")
    print(f"    - Influence spread: {rlsetgwo_spread:.2f}")
    print(f"  Improvement: {(rlsetgwo_spread - dd_spread) / dd_spread * 100:.2f}%")


if __name__ == "__main__":
    basic_usage()
    advanced_usage()
    compare_with_traditional()
