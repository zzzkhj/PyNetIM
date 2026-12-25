# -*- coding: utf-8 -*-
"""Seed node quality evaluation metrics.

Provides evaluation metric functions for the quality of seed node sets.
"""

from typing import List, Set, Dict, Optional, Union, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from ..graph import IMGraph


def neighbor_coverage(
    graph: 'IMGraph',
    seeds: Set[int]
) -> float:
    """Compute the neighbor coverage of seed nodes.

    Neighbor coverage = number of unique neighbors of seed nodes / total number of nodes

    Args:
        graph: Graph object.
        seeds: Set of seed nodes.

    Returns:
        float: Neighbor coverage in [0, 1].

    Example:
        >>> from pynetim.evaluation import neighbor_coverage
        >>> coverage = neighbor_coverage(graph, seeds)
        >>> print(f"Neighbor coverage: {coverage:.2%}")
    """
    if len(seeds) == 0 or graph.num_nodes <= 0:
        return 0.0

    neighbors = set()
    for seed in seeds:
        neighbors.update(graph.out_neighbors(seed))

    neighbors -= seeds

    return len(neighbors) / graph.num_nodes


def degree_statistics(
    graph: 'IMGraph',
    seeds: Set[int]
) -> Dict[str, float]:
    """Compute degree statistics of seed nodes.

    Args:
        graph: Graph object.
        seeds: Set of seed nodes.

    Returns:
        Dict[str, float]: Statistics including:
            - mean_degree: mean degree
            - max_degree: maximum degree
            - min_degree: minimum degree
            - std_degree: standard deviation of degrees

    Example:
        >>> from pynetim.evaluation import degree_statistics
        >>> stats = degree_statistics(graph, seeds)
        >>> print(f"Mean degree: {stats['mean_degree']:.2f}")
    """
    if len(seeds) == 0:
        return {
            'mean_degree': 0.0,
            'max_degree': 0,
            'min_degree': 0,
            'std_degree': 0.0
        }

    degrees = graph.batch_out_degree(list(seeds))

    return {
        'mean_degree': float(np.mean(degrees)),
        'max_degree': int(np.max(degrees)),
        'min_degree': int(np.min(degrees)),
        'std_degree': float(np.std(degrees))
    }


def degree_distribution(
    graph: 'IMGraph',
    seeds: Set[int]
) -> Dict[int, int]:
    """Compute the degree distribution of seed nodes.

    Args:
        graph: Graph object.
        seeds: Set of seed nodes.

    Returns:
        Dict[int, int]: Mapping from degree value to node count.

    Example:
        >>> from pynetim.evaluation import degree_distribution
        >>> dist = degree_distribution(graph, seeds)
        >>> print(f"Degree 5: {dist.get(5, 0)} nodes")
    """
    distribution = {}
    for seed in seeds:
        degree = graph.out_degree(seed)
        distribution[degree] = distribution.get(degree, 0) + 1

    return distribution


def mean_centrality(
    graph: 'IMGraph',
    seeds: Set[int],
    centrality_type: str = 'degree'
) -> float:
    """Compute the average centrality of seed nodes.

    Args:
        graph: Graph object.
        seeds: Set of seed nodes.
        centrality_type: Centrality type, one of:
            - 'degree': degree centrality
            - 'in_degree': in-degree centrality
            - 'out_degree': out-degree centrality

    Returns:
        float: Average centrality value.

    Example:
        >>> from pynetim.evaluation import mean_centrality
        >>> centrality = mean_centrality(graph, seeds, centrality_type='degree')
    """
    if len(seeds) == 0:
        return 0.0

    n = graph.num_nodes
    if n <= 1:
        return 0.0

    if centrality_type == 'degree':
        centralities = [graph.degree(seed) / (n - 1) for seed in seeds]
    elif centrality_type == 'in_degree':
        centralities = [graph.in_degree(seed) / (n - 1) for seed in seeds]
    elif centrality_type == 'out_degree':
        centralities = [graph.out_degree(seed) / (n - 1) for seed in seeds]
    else:
        raise ValueError(f"Unknown centrality type: {centrality_type}")

    return float(np.mean(centralities))


def seed_overlap(
    seeds1: Set[int],
    seeds2: Set[int]
) -> float:
    """Compute the overlap ratio between two seed node sets.

    Jaccard similarity = ``|S1 ∩ S2| / |S1 ∪ S2|``

    Args:
        seeds1: First set of seed nodes.
        seeds2: Second set of seed nodes.

    Returns:
        float: Overlap ratio in [0, 1].

    Example:
        >>> from pynetim.evaluation import seed_overlap
        >>> overlap = seed_overlap(seeds1, seeds2)
        >>> print(f"Overlap: {overlap:.2%}")
    """
    if len(seeds1) == 0 and len(seeds2) == 0:
        return 1.0

    intersection = len(seeds1 & seeds2)
    union = len(seeds1 | seeds2)

    return intersection / union if union > 0 else 0.0


def seed_diversity(
    graph: 'IMGraph',
    seeds: Set[int]
) -> float:
    """Compute the diversity of seed nodes.

    Diversity is evaluated based on the average distance between seed nodes.

    Args:
        graph: Graph object.
        seeds: Set of seed nodes.

    Returns:
        float: Diversity score in [0, 1].
            - 1.0 means seed nodes are widely spread
            - 0.0 means seed nodes are tightly clustered

    Example:
        >>> from pynetim.evaluation import seed_diversity
        >>> diversity = seed_diversity(graph, seeds)
    """
    from .influence_metrics import average_shortest_distance

    if len(seeds) < 2:
        return 0.0

    avg_distance = average_shortest_distance(graph, seeds)

    if avg_distance < 0:
        return 0.0

    max_possible_distance = graph.num_nodes - 1
    if max_possible_distance <= 0:
        return 0.0

    return float(min(avg_distance / max_possible_distance, 1.0))


def weight_statistics(
    graph: 'IMGraph',
    seeds: Set[int]
) -> Dict[str, float]:
    """Compute weight statistics of edges related to seed nodes.

    Args:
        graph: Graph object.
        seeds: Set of seed nodes.

    Returns:
        Dict[str, float]: Statistics including:
            - mean_weight: mean weight
            - max_weight: maximum weight
            - min_weight: minimum weight
            - total_weight: total weight

    Example:
        >>> from pynetim.evaluation import weight_statistics
        >>> stats = weight_statistics(graph, seeds)
        >>> print(f"Mean weight: {stats['mean_weight']:.4f}")
    """
    if len(seeds) == 0:
        return {
            'mean_weight': 0.0,
            'max_weight': 0.0,
            'min_weight': 0.0,
            'total_weight': 0.0
        }

    weights = []
    for seed in seeds:
        for neighbor in graph.out_neighbors(seed):
            weight = graph.get_edge_weight(seed, neighbor)
            if weight is not None:
                weights.append(weight)

    if len(weights) == 0:
        return {
            'mean_weight': 0.0,
            'max_weight': 0.0,
            'min_weight': 0.0,
            'total_weight': 0.0
        }

    return {
        'mean_weight': float(np.mean(weights)),
        'max_weight': float(np.max(weights)),
        'min_weight': float(np.min(weights)),
        'total_weight': float(np.sum(weights))
    }


def clustering_coefficient(
    graph: 'IMGraph',
    seeds: Set[int]
) -> float:
    """Compute the average clustering coefficient of seed nodes.

    The clustering coefficient measures how densely a node's neighbors are connected.

    Args:
        graph: Graph object.
        seeds: Set of seed nodes.

    Returns:
        float: Average clustering coefficient in [0, 1].

    Example:
        >>> from pynetim.evaluation import clustering_coefficient
        >>> cc = clustering_coefficient(graph, seeds)
        >>> print(f"Clustering coefficient: {cc:.4f}")
    """
    if len(seeds) == 0:
        return 0.0

    coefficients = []

    for seed in seeds:
        neighbors = list(graph.out_neighbors(seed))
        k = len(neighbors)

        if k < 2:
            coefficients.append(0.0)
            continue

        actual_edges = 0
        for i in range(len(neighbors)):
            for j in range(i + 1, len(neighbors)):
                if graph.has_edge(neighbors[i], neighbors[j]):
                    actual_edges += 1

        possible_edges = k * (k - 1) / 2
        cc = actual_edges / possible_edges if possible_edges > 0 else 0.0
        coefficients.append(cc)

    return float(np.mean(coefficients))
