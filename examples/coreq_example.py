"""
Example usage of the CoreQAlgorithm

CoreQ: K-core based Q-learning framework for Influence Maximization
Paper: Expert Systems With Applications, 2025
"""

from pynetim import IMGraph
from pynetim.algorithms.reinforcement_learning import CoreQAlgorithm
from pynetim.utils import generate_er_graph


def basic_usage():
    """Basic usage example"""
    print("=" * 60)
    print("Example 1: Basic usage")
    print("=" * 60)
    
    edges = [
        (0, 1, 0.1), (0, 2, 0.15),
        (1, 2, 0.2), (1, 3, 0.1),
        (2, 3, 0.25), (2, 4, 0.1),
        (3, 4, 0.15), (3, 5, 0.2),
    ]
    
    graph = IMGraph(edges, directed=True)
    
    algo = CoreQAlgorithm(
        graph,
        n_candidates=20,
        episodes=100,
        random_seed=42
    )
    
    k = 3
    seeds = algo.run(k=k)
    
    print(f"\nGraph information:")
    print(f"  Number of nodes: {graph.num_nodes}")
    print(f"  Number of edges: {graph.num_edges}")
    print(f"\nSelected seed nodes (k={k}): {seeds}")


def custom_parameters():
    """Custom parameters example"""
    print("\n" + "=" * 60)
    print("Example 2: Custom parameters")
    print("=" * 60)
    
    graph = generate_er_graph(n=100, p=0.1, random_seed=42)
    
    algo = CoreQAlgorithm(
        graph,
        n_candidates=50,
        episodes=200,
        alpha=0.2,
        gamma=0.95,
        epsilon=0.3,
        random_seed=42
    )
    
    seeds = algo.run(k=5)
    
    print(f"\nParameter settings:")
    print(f"  n_candidates: {algo.n_candidates}")
    print(f"  episodes: {algo.episodes}")
    print(f"  alpha (learning rate): {algo.alpha}")
    print(f"  gamma (discount factor): {algo.gamma}")
    print(f"  epsilon (exploration rate): {algo.epsilon}")
    print(f"\nSelected seed nodes: {seeds}")


def compare_with_tcq():
    """CoreQ vs TCQ comparison example"""
    print("\n" + "=" * 60)
    print("Example 3: CoreQ vs TCQ comparison")
    print("=" * 60)
    
    from pynetim.algorithms.reinforcement_learning import TCQAlgorithm
    
    graph = generate_er_graph(n=50, p=0.1, random_seed=42)
    
    print(f"\nGraph information: {graph.num_nodes} nodes, {graph.num_edges} edges")
    
    # CoreQ: traditional IM
    algo_coreq = CoreQAlgorithm(
        graph,
        n_candidates=30,
        episodes=50,
        random_seed=42
    )
    seeds_coreq = algo_coreq.run(k=3)
    
    # TCQ: Targeted IM
    algo_tcq = TCQAlgorithm(
        graph,
        n_candidates=30,
        episodes=50,
        random_seed=42
    )
    seeds_tcq = algo_tcq.run(k=3)
    
    print(f"\nCoreQAlgorithm seed nodes: {seeds_coreq}")
    print(f"TCQAlgorithm seed nodes: {seeds_tcq}")
    
    print(f"\nDifferences:")
    print(f"  CoreQ: traditional IM, maximum likelihood candidate selection")
    print(f"  TCQ: Targeted IM, supports target node filtering")


if __name__ == "__main__":
    basic_usage()
    custom_parameters()
    compare_with_tcq()
    
    print("\n" + "=" * 60)
    print("Example run complete!")
    print("=" * 60)
