"""
Example usage of the TCQ algorithm

TCQ: Targeted Core-based Q-learning framework
Paper: Neurocomputing, 2025
"""

from pynetim import IMGraph
from pynetim.algorithms.reinforcement_learning import TCQAlgorithm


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
    print(f"Graph: {graph.num_nodes} nodes, {graph.num_edges} edges")
    
    algo = TCQAlgorithm(
        graph,
        alpha=0.1,
        gamma=0.9,
        epsilon=0.5,
        n_candidates=6,
        episodes=100,
        random_seed=42
    )
    
    k = 3
    seeds = algo.run(k=k)
    
    print(f"\nSelected seed nodes: {seeds}")
    print(f"Number of seed nodes: {len(seeds)}")


def parameter_tuning():
    """Parameter tuning example"""
    print("\n" + "=" * 60)
    print("Example 2: Adjusting algorithm parameters")
    print("=" * 60)
    
    edges = [
        (0, 1, 0.1), (0, 2, 0.15),
        (1, 2, 0.2), (1, 3, 0.1),
        (2, 3, 0.25), (2, 4, 0.1),
        (3, 4, 0.15), (3, 5, 0.2),
        (4, 5, 0.1), (4, 6, 0.15),
    ]
    
    graph = IMGraph(edges, directed=True)
    
    configs = [
        {
            'name': 'Default parameters',
            'params': {}
        },
        {
            'name': 'High exploration rate',
            'params': {
                'epsilon': 0.8
            }
        },
        {
            'name': 'High learning rate',
            'params': {
                'alpha': 0.3
            }
        }
    ]
    
    k = 3
    
    for config in configs:
        print(f"\nConfiguration: {config['name']}")
        
        algo = TCQAlgorithm(
            graph,
            episodes=50,
            random_seed=42,
            **config['params']
        )
        
        seeds = algo.run(k=k)
        
        print(f"  Seed nodes: {seeds}")


def targeted_im():
    """Target-constrained influence maximization example"""
    print("\n" + "=" * 60)
    print("Example 3: Target-constrained influence maximization")
    print("=" * 60)
    
    edges = [
        (0, 1, 0.1), (0, 2, 0.15),
        (1, 2, 0.2), (1, 3, 0.1),
        (2, 3, 0.25), (2, 4, 0.1),
        (3, 4, 0.15), (3, 5, 0.2),
    ]
    
    graph = IMGraph(edges, directed=True)
    
    node_labels = {
        0: 'Type 1', 1: 'Type 1', 2: 'Type 2',
        3: 'Type 2', 4: 'Type 1', 5: 'Type 2'
    }
    
    target_labels = {'Type 1'}
    
    print("Node labels:")
    for node, label in node_labels.items():
        print(f"  Node {node}: {label}")
    
    print(f"\nTarget labels: {target_labels}")
    
    algo = TCQAlgorithm(
        graph,
        target_labels=target_labels,
        node_labels=node_labels,
        episodes=50,
        random_seed=42
    )
    
    k = 3
    seeds = algo.run(k=k)
    
    print(f"\nSelected seed nodes: {seeds}")


if __name__ == "__main__":
    basic_usage()
    parameter_tuning()
    targeted_im()
    
    print("\n" + "=" * 60)
    print("✅ All examples run complete!")
    print("=" * 60)
