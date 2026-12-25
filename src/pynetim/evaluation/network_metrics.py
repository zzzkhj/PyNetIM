# -*- coding: utf-8 -*-
"""Network structure evaluation metrics.

Provides evaluation metric functions for network structure characteristics.
"""

from typing import List, Set, Dict, Optional, TYPE_CHECKING
import numpy as np
from collections import Counter

if TYPE_CHECKING:
    from ..graph import IMGraph


def distribution_entropy(
    graph: 'IMGraph',
    seeds: Set[int]
) -> float:
    """Compute the entropy of the seed nodes' degree distribution.

    Higher entropy indicates a more even distribution of seed nodes.

    Args:
        graph: Graph object.
        seeds: Set of seed nodes.

    Returns:
        float: Distribution entropy in [0, 1].
            - 1.0 means completely uniform distribution
            - 0.0 means completely concentrated distribution

    Example:
        >>> from pynetim.evaluation import distribution_entropy
        >>> entropy = distribution_entropy(graph, seeds)
        >>> print(f"Distribution entropy: {entropy:.4f}")
    """
    if len(seeds) == 0:
        return 0.0

    degrees = graph.batch_out_degree(list(seeds))

    degree_counts = Counter(degrees)

    total = len(seeds)
    probabilities = [count / total for count in degree_counts.values()]

    entropy = -sum(p * np.log(p) for p in probabilities if p > 0)

    max_entropy = np.log(len(degree_counts)) if len(degree_counts) > 1 else 1.0

    return entropy / max_entropy if max_entropy > 0 else 0.0


def local_clustering(
    graph: 'IMGraph',
    seeds: Set[int]
) -> float:
    """Compute the local clustering coefficient of seed nodes.

    Evaluates how tightly connected the neighborhoods around seed nodes are.

    Args:
        graph: Graph object.
        seeds: Set of seed nodes.

    Returns:
        float: Average local clustering coefficient in [0, 1].

    Example:
        >>> from pynetim.evaluation import local_clustering
        >>> clustering = local_clustering(graph, seeds)
        >>> print(f"Local clustering: {clustering:.4f}")
    """
    from .seed_quality_metrics import clustering_coefficient

    return clustering_coefficient(graph, seeds)


def reachability(
    graph: 'IMGraph',
    seeds: Set[int]
) -> float:
    """Compute the reachability of seed nodes.

    Reachability = number of nodes reachable from seed nodes / total number of nodes

    Args:
        graph: Graph object.
        seeds: Set of seed nodes.

    Returns:
        float: Reachability in [0, 1].

    Example:
        >>> from pynetim.evaluation import reachability
        >>> reach = reachability(graph, seeds)
        >>> print(f"Reachability: {reach:.2%}")
    """
    if len(seeds) == 0 or graph.num_nodes <= 0:
        return 0.0

    from collections import deque

    reachable_nodes = set(seeds)

    for seed in seeds:
        visited = {seed}
        queue = deque([seed])

        while queue:
            node = queue.popleft()
            for neighbor in graph.out_neighbors(node):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        reachable_nodes.update(visited)

    return len(reachable_nodes) / graph.num_nodes
