# -*- coding: utf-8 -*-
"""Ranking evaluation metrics.

Provides evaluation metric functions for the stability and monotonicity of seed node rankings.
"""

from typing import List, Dict, Tuple, Optional, Union
import numpy as np

try:
    from scipy.stats import kendalltau, spearmanr
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def kendall_tau(
    ranking1: Union[List[int], np.ndarray],
    ranking2: Union[List[int], np.ndarray],
    variant: str = 'b'
) -> Tuple[float, float]:
    """Compute Kendall's Tau between two rankings.

    Kendall's Tau measures the correlation between two ranking sequences and is
    suitable for evaluating the consistency of seed node rankings produced by
    different algorithms.

    Args:
        ranking1: First ranking sequence (list of node IDs).
        ranking2: Second ranking sequence (list of node IDs).
        variant: Kendall's Tau variant, either 'b' or 'c'.
                Defaults to 'b', which handles tied ranks.

    Returns:
        Tuple[float, float]: (tau coefficient, p-value)
            - tau coefficient in [-1, 1]; 1 means identical, -1 means completely opposite
            - p-value indicates statistical significance

    Raises:
        ImportError: Raised if scipy is not installed.
        ValueError: Raised if input lengths do not match.

    Example:
        >>> from pynetim.evaluation import kendall_tau
        >>> seeds_algo1 = [0, 1, 2, 3, 4]
        >>> seeds_algo2 = [0, 2, 1, 3, 4]
        >>> tau, p = kendall_tau(seeds_algo1, seeds_algo2)
        >>> print(f"Kendall's Tau: {tau:.4f}, p-value: {p:.4f}")

    References:
        Kendall, M. G. (1938). A new measure of rank correlation.
        Biometrika, 30(1/2), 81-93.
    """
    if not SCIPY_AVAILABLE:
        raise ImportError(
            "scipy is required for kendall_tau. "
            "Install it with: pip install scipy"
        )

    ranking1 = np.array(ranking1)
    ranking2 = np.array(ranking2)

    if len(ranking1) != len(ranking2):
        raise ValueError(
            f"Rankings must have the same length. "
            f"Got {len(ranking1)} and {len(ranking2)}."
        )

    if len(ranking1) == 0:
        raise ValueError("Rankings cannot be empty.")

    result = kendalltau(ranking1, ranking2, variant=variant)
    return result.correlation, result.pvalue


def spearman_correlation(
    ranking1: Union[List[int], np.ndarray],
    ranking2: Union[List[int], np.ndarray]
) -> Tuple[float, float]:
    """Compute Spearman's rank correlation coefficient between two rankings.

    Spearman's correlation evaluates the monotonic relationship between two rankings
    and is suitable for assessing the correlation of seed node rankings.

    Args:
        ranking1: First ranking sequence.
        ranking2: Second ranking sequence.

    Returns:
        Tuple[float, float]: (correlation coefficient, p-value)
            - correlation coefficient in [-1, 1]
            - p-value indicates statistical significance

    Raises:
        ImportError: Raised if scipy is not installed.
        ValueError: Raised if input lengths do not match.

    Example:
        >>> from pynetim.evaluation import spearman_correlation
        >>> ranking1 = [1, 2, 3, 4, 5]
        >>> ranking2 = [1, 3, 2, 4, 5]
        >>> rho, p = spearman_correlation(ranking1, ranking2)
    """
    if not SCIPY_AVAILABLE:
        raise ImportError(
            "scipy is required for spearman_correlation. "
            "Install it with: pip install scipy"
        )

    ranking1 = np.array(ranking1)
    ranking2 = np.array(ranking2)

    if len(ranking1) != len(ranking2):
        raise ValueError(
            f"Rankings must have the same length. "
            f"Got {len(ranking1)} and {len(ranking2)}."
        )

    if len(ranking1) == 0:
        raise ValueError("Rankings cannot be empty.")

    result = spearmanr(ranking1, ranking2)
    return result.correlation, result.pvalue


def monotonicity_score(
    values: Union[List[float], np.ndarray]
) -> float:
    """Compute the monotonicity score of a node importance ranking.

    The monotonicity metric measures whether a ranking algorithm can effectively
    distinguish the importance of different nodes. If the algorithm assigns a
    unique importance value to every node, monotonicity is close to 1; if many
    nodes share the same importance value, monotonicity decreases.

    Formula:
        M = (N_unique - 1) / (N_total - 1)

    where:
        - N_unique: number of distinct importance values
        - N_total: total number of nodes
        - M lies in [0, 1]
        - M → 1 means the ranking algorithm has good discrimination
        - M → 0 means all nodes have the same importance value

    Args:
        values: Sequence of node importance scores.

    Returns:
        float: Monotonicity score in [0, 1].
            - 1.0 means all nodes have unique importance values (perfect discrimination)
            - 0.0 means all nodes have the same importance value (no discrimination)

    Example:
        >>> from pynetim.evaluation import monotonicity_score
        >>> # All values are distinct, so monotonicity is high
        >>> values1 = [1.0, 2.0, 3.0, 4.0, 5.0]
        >>> score1 = monotonicity_score(values1)
        >>> print(f"Monotonicity: {score1:.4f}")  # 1.0

        >>> # Duplicate values reduce monotonicity
        >>> values2 = [1.0, 2.0, 2.0, 4.0, 5.0]
        >>> score2 = monotonicity_score(values2)
        >>> print(f"Monotonicity: {score2:.4f}")  # 0.75

        >>> # All values are equal, so monotonicity is 0
        >>> values3 = [3.0, 3.0, 3.0, 3.0, 3.0]
        >>> score3 = monotonicity_score(values3)
        >>> print(f"Monotonicity: {score3:.4f}")  # 0.0

    References:
        - A novel voting measure for identifying influential nodes in complex
          networks based on local structure. Scientific Reports, 2025.
        - Monotonicity evaluation of node importance ranking algorithms in complex networks.
    """
    values = np.array(values)

    if len(values) < 2:
        return 1.0

    unique_values = np.unique(values)
    n_unique = len(unique_values)
    n_total = len(values)

    if n_unique == 1:
        return 0.0

    monotonicity = (n_unique - 1) / (n_total - 1)

    return float(monotonicity)


def ranking_distance(
    ranking1: Union[List[int], np.ndarray],
    ranking2: Union[List[int], np.ndarray],
    metric: str = 'kendall'
) -> float:
    """Compute the distance between two rankings.

    Args:
        ranking1: First ranking sequence.
        ranking2: Second ranking sequence.
        metric: Distance metric, one of:
            - 'kendall': normalized Kendall distance (number of discordant pairs / total pairs, in [0, 1])
            - 'spearman': Spearman distance (sum of squared rank differences)
            - 'hamming': Hamming distance (fraction of differing positions, in [0, 1])

    Returns:
        float: Ranking distance; smaller means more similar rankings.

    Raises:
        ValueError: Raised if the metric is unsupported.

    Example:
        >>> from pynetim.evaluation import ranking_distance
        >>> ranking1 = [0, 1, 2, 3, 4]
        >>> ranking2 = [0, 2, 1, 3, 4]
        >>> distance = ranking_distance(ranking1, ranking2, metric='kendall')
    """
    ranking1 = np.array(ranking1)
    ranking2 = np.array(ranking2)

    if len(ranking1) != len(ranking2):
        raise ValueError("Rankings must have the same length.")

    n = len(ranking1)
    if n == 0:
        return 0.0

    if metric == 'kendall':
        n_swaps = 0
        for i in range(n):
            for j in range(i + 1, n):
                if (ranking1[i] < ranking1[j]) != (ranking2[i] < ranking2[j]):
                    n_swaps += 1
        max_swaps = n * (n - 1) / 2
        return n_swaps / max_swaps if max_swaps > 0 else 0.0

    elif metric == 'spearman':
        rank1 = np.argsort(np.argsort(ranking1))
        rank2 = np.argsort(np.argsort(ranking2))
        return np.sum((rank1 - rank2) ** 2)

    elif metric == 'hamming':
        return np.sum(ranking1 != ranking2) / n

    else:
        raise ValueError(
            f"Unknown metric: {metric}. "
            f"Supported metrics: 'kendall', 'spearman', 'hamming'."
        )


def ranking_stability(
    rankings: List[Union[List[int], np.ndarray]],
    method: str = 'kendall'
) -> float:
    """Compute the average stability across multiple rankings.

    Evaluates the consistency of rankings produced by multiple runs of an algorithm.

    Args:
        rankings: List of multiple ranking sequences.
        method: Stability calculation method, one of:
            - 'kendall': use Kendall's coefficient
            - 'spearman': use Spearman's coefficient
            - 'overlap': use Top-K overlap ratio

    Returns:
        float: Average stability score in [0, 1].

    Example:
        >>> from pynetim.evaluation import ranking_stability
        >>> rankings = [
        ...     [0, 1, 2, 3, 4],
        ...     [0, 2, 1, 3, 4],
        ...     [0, 1, 2, 4, 3]
        ... ]
        >>> stability = ranking_stability(rankings)
    """
    if len(rankings) < 2:
        return 1.0

    scores = []
    n = len(rankings)

    for i in range(n):
        for j in range(i + 1, n):
            if method == 'kendall':
                tau, _ = kendall_tau(rankings[i], rankings[j])
                scores.append((tau + 1) / 2)
            elif method == 'spearman':
                rho, _ = spearman_correlation(rankings[i], rankings[j])
                scores.append((rho + 1) / 2)
            elif method == 'overlap':
                from .influence_metrics import top_k_overlap
                k = min(len(rankings[i]), len(rankings[j]))
                scores.append(top_k_overlap(rankings[i], rankings[j], k) if k > 0 else 1.0)
            else:
                raise ValueError(f"Unknown method: {method}")

    return float(np.mean(scores))
