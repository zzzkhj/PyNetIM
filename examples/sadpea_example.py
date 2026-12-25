"""
Example usage of the SADPEAAlgorithm

SADPEAAlgorithm: Structure-aware Dual Probability Evolutionary Adaptive Algorithm
Paper: Information Sciences, 2025
"""

from pynetim import IMGraph
from pynetim.algorithms.population import SADPEAAlgorithm

# Example 1: Basic usage
def basic_usage():
    """Basic usage example"""
    print("=" * 60)
    print("Example 1: Basic usage")
    print("=" * 60)
    
    # Create a graph
    edges = [
        (0, 1, 0.1), (0, 2, 0.15),
        (1, 2, 0.2), (1, 3, 0.1),
        (2, 3, 0.25), (2, 4, 0.1),
        (3, 4, 0.15), (3, 5, 0.2),
    ]
    
    graph = IMGraph(edges, directed=True)
    print(f"Graph: {graph.num_nodes} nodes, {graph.num_edges} edges")
    
    # Initialize the algorithm
    algo = SADPEAAlgorithm(
        graph,
        pop_size=20,          # Population size
        max_iter=50,          # Maximum number of generations
        random_seed=42        # Random seed
    )
    
    # Run the algorithm
    k = 3  # Number of seed nodes
    seeds = algo.run(k=k)
    
    # Print results
    print(f"\nSelected seed nodes: {seeds}")
    print(f"Number of seed nodes: {len(seeds)}")


# Example 2: Custom node costs
def custom_costs():
    """Custom node costs example"""
    print("\n" + "=" * 60)
    print("Example 2: Custom node costs")
    print("=" * 60)
    
    # Create a graph
    edges = [
        (0, 1, 0.1), (0, 2, 0.15),
        (1, 2, 0.2), (1, 3, 0.1),
        (2, 3, 0.25), (2, 4, 0.1),
    ]
    
    graph = IMGraph(edges, directed=True)
    
    # Custom node costs
    node_costs = {
        0: 1.5, 1: 2.0, 2: 1.0,
        3: 1.8, 4: 1.2
    }
    
    print("Custom node costs:")
    for node, cost in node_costs.items():
        print(f"  Node {node}: cost {cost}")
    
    # Initialize the algorithm (using custom costs)
    algo = SADPEAAlgorithm(
        graph,
        pop_size=20,
        max_iter=50,
        node_costs=node_costs,
        random_seed=42
    )
    
    # Run the algorithm
    k = 3
    seeds = algo.run(k=k)
    
    print(f"\nSelected seed nodes: {seeds}")


# Example 3: Adjusting algorithm parameters
def parameter_tuning():
    """Parameter tuning example"""
    print("\n" + "=" * 60)
    print("Example 3: Adjusting algorithm parameters")
    print("=" * 60)
    
    # Create a graph
    edges = [
        (0, 1, 0.1), (0, 2, 0.15),
        (1, 2, 0.2), (1, 3, 0.1),
        (2, 3, 0.25), (2, 4, 0.1),
        (3, 4, 0.15), (3, 5, 0.2),
        (4, 5, 0.1), (4, 6, 0.15),
    ]
    
    graph = IMGraph(edges, directed=True)
    
    # Test different parameters
    configs = [
        {
            'name': 'Default parameters',
            'params': {}
        },
        {
            'name': 'High mutation rate',
            'params': {
                'mp_1': 0.4,
                'mp_2': 0.2
            }
        },
        {
            'name': 'High crossover rate',
            'params': {
                'cp': 0.8
            }
        }
    ]
    
    k = 3
    
    for config in configs:
        print(f"\nConfiguration: {config['name']}")
        
        algo = SADPEAAlgorithm(
            graph,
            pop_size=20,
            max_iter=50,
            random_seed=42,
            **config['params']
        )
        
        seeds = algo.run(k=k)
        
        print(f"  Seed nodes: {seeds}")
        print(f"  Number of seeds: {len(seeds)}")


# Example 4: Inspecting node influence
def node_influence_analysis():
    """Node influence analysis example"""
    print("\n" + "=" * 60)
    print("Example 4: Node influence analysis")
    print("=" * 60)
    
    # Create a graph
    edges = [
        (0, 1, 0.1), (0, 2, 0.15),
        (1, 2, 0.2), (1, 3, 0.1),
        (2, 3, 0.25), (2, 4, 0.1),
        (3, 4, 0.15), (3, 5, 0.2),
    ]
    
    graph = IMGraph(edges, directed=True)
    
    # Initialize the algorithm
    algo = SADPEAAlgorithm(graph, random_seed=42)
    
    print("\nNode influence evaluation (MDD values):")
    print("-" * 40)
    
    # Sort by influence
    sorted_nodes = sorted(algo.node_influence.items(),
                         key=lambda x: x[1], reverse=True)
    
    for node, influence in sorted_nodes:
        cost = algo.node_costs[node]
        ratio = influence / cost
        print(f"Node {node}: influence={influence:.2f}, "
              f"cost={cost:.2f}, ratio={ratio:.2f}")


if __name__ == "__main__":
    # Run all examples
    basic_usage()
    custom_costs()
    parameter_tuning()
    node_influence_analysis()
    
    print("\n" + "=" * 60)
    print("✅ All examples run complete!")
    print("=" * 60)
