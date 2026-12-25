# -*- coding: utf-8 -*-
"""Evaluation metrics module.

Provides various evaluation metric functions for influence maximization algorithms.

Modules:
- ranking_metrics: ranking stability metrics
- influence_metrics: influence diffusion metrics
- seed_quality_metrics: seed node quality metrics
- network_metrics: network structure metrics
"""

from .ranking_metrics import (
    kendall_tau,
    spearman_correlation,
    monotonicity_score,
    ranking_distance,
    ranking_stability,
)

from .influence_metrics import (
    average_shortest_distance,
    top_k_accuracy,
    top_k_overlap,
)

from .seed_quality_metrics import (
    neighbor_coverage,
    degree_statistics,
    degree_distribution,
    mean_centrality,
    seed_overlap,
    seed_diversity,
    weight_statistics,
    clustering_coefficient,
)

from .network_metrics import (
    distribution_entropy,
    local_clustering,
    reachability,
)

__all__ = [
    # Ranking metrics
    'kendall_tau',
    'spearman_correlation',
    'monotonicity_score',
    'ranking_distance',
    'ranking_stability',

    # Influence metrics
    'average_shortest_distance',
    'top_k_accuracy',
    'top_k_overlap',

    # Seed quality metrics
    'neighbor_coverage',
    'degree_statistics',
    'degree_distribution',
    'mean_centrality',
    'seed_overlap',
    'seed_diversity',
    'weight_statistics',
    'clustering_coefficient',

    # Network metrics
    'distribution_entropy',
    'local_clustering',
    'reachability',
]
