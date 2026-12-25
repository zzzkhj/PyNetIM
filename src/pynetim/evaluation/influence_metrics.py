# -*- coding: utf-8 -*-
"""Influence evaluation metrics.

Provides evaluation metric functions for influence diffusion effectiveness.
"""

from typing import List, Set, Dict, Optional, Union, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from ..graph import IMGraph


def average_shortest_distance(
    graph: 'IMGraph',
    seeds: Set[int],
    use_weight: bool = False
) -> float:
    """Compute the average shortest distance between seed nodes.

    Args:
        graph: Graph object.
        seeds: Set of seed nodes.
        use_weight: Whether to use edge weights for distance. Defaults to False (hop count).

    Returns:
        float: Average shortest distance. Returns -1 if any pair of seed nodes is unreachable.

    Note:
        For directed graphs, the shorter reachable distance of the two directions is used
        for each pair of seed nodes, so the result does not depend on set iteration order.

    Example:
        >>> from pynetim.evaluation import average_shortest_distance
        >>> # Hop-based
        >>> avg_dist = average_shortest_distance(graph, seeds)
        >>> # Weight-based
        >>> avg_dist = average_shortest_distance(graph, seeds, use_weight=True)
    """
    from ..utils import shortest_path_length

    if len(seeds) < 2:
        return 0.0

    seeds_list = sorted(seeds)
    distances = []

    for i in range(len(seeds_list)):
        for j in range(i + 1, len(seeds_list)):
            u, v = seeds_list[i], seeds_list[j]
            d_uv = shortest_path_length(graph, u, v, use_weight)
            d_vu = shortest_path_length(graph, v, u, use_weight)
            if d_uv is None and d_vu is None:
                return -1.0
            if d_uv is None:
                distances.append(d_vu)
            elif d_vu is None:
                distances.append(d_uv)
            else:
                distances.append(min(d_uv, d_vu))

    return float(np.mean(distances))


def top_k_accuracy(
    predicted_seeds: Union[Set[int], List[int]],
    ground_truth_seeds: Union[Set[int], List[int]],
    k: Optional[int] = None
) -> float:
    """Compute Top-K accuracy.

    Evaluates how much the predicted seed nodes overlap with the ground-truth seed nodes.

    Args:
        predicted_seeds: Predicted seed nodes (ordered by importance).
        ground_truth_seeds: Ground-truth seed nodes.
        k: The K value for Top-K. Defaults to min(len(predicted), len(ground_truth)).

    Returns:
        float: Top-K accuracy in [0, 1].
            - 1.0 means complete overlap
            - 0.0 means no overlap

    Example:
        >>> from pynetim.evaluation import top_k_accuracy
        >>> predicted = [0, 1, 2, 3, 4]
        >>> ground_truth = [0, 2, 1, 5, 6]
        >>> acc = top_k_accuracy(predicted, ground_truth, k=3)
        >>> print(f"Top-3 accuracy: {acc:.2%}")
    """
    predicted = list(predicted_seeds)
    ground_truth = set(ground_truth_seeds)

    if k is not None:
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer or None")
        if k < 0:
            raise ValueError("k must be a non-negative integer")

    if k is None:
        k = min(len(predicted), len(ground_truth))

    k = min(k, len(predicted), len(ground_truth))

    if k == 0:
        return 0.0

    top_k_predicted = set(predicted[:k])

    intersection = len(top_k_predicted & ground_truth)

    return intersection / k


def top_k_overlap(
    ranking1: Union[List[int], Set[int]],
    ranking2: Union[List[int], Set[int]],
    k: int
) -> float:
    """Compute the overlap ratio of two rankings at the Top-K positions.

    Evaluates how much the seed node sets selected by different algorithms overlap.

    Args:
        ranking1: First ranking sequence (list of node IDs).
        ranking2: Second ranking sequence (list of node IDs).
        k: The K value for Top-K.

    Returns:
        float: Overlap ratio in [0, 1].
            - 1.0 means complete overlap
            - 0.0 means no overlap

    Example:
        >>> from pynetim.evaluation import top_k_overlap
        >>> ranking1 = [0, 1, 2, 3, 4, 5]
        >>> ranking2 = [0, 2, 1, 4, 3, 5]
        >>> overlap = top_k_overlap(ranking1, ranking2, k=3)
        >>> print(f"Top-3 overlap: {overlap:.4f}")
    """
    ranking1 = list(ranking1)
    ranking2 = list(ranking2)

    if k <= 0:
        raise ValueError("k must be positive.")

    k = min(k, len(ranking1), len(ranking2))
    if k <= 0:
        return 0.0

    top_k_set1 = set(ranking1[:k])
    top_k_set2 = set(ranking2[:k])

    intersection = len(top_k_set1 & top_k_set2)

    return intersection / k
