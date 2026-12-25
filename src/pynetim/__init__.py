# -*- coding: utf-8 -*-
"""PyNetIM: a network diffusion and algorithm toolkit for influence maximization."""

__version__ = "1.0.0"
__author__ = "Zhang Kaijing"

from . import graph
from . import diffusion_model
from . import utils
from . import algorithms
from . import evaluation
from . import timing
from . import weights
from . import embedding
from . import visualization
from . import random

from .graph import IMGraph
from .diffusion_model import (
    IndependentCascadeModel,
    LinearThresholdModel,
    SusceptibleInfectedModel,
    SusceptibleInfectedRecoveredModel,
    BaseCallbackDiffusionModel,
    BaseMultiprocessDiffusionModel,
)
from .utils import (
    renumber_edges,
    to_networkx,
    to_igraph,
    to_scipy_sparse,
    to_pyg,
    from_networkx,
    from_igraph,
    from_scipy_sparse,
    from_pyg,
    load_edgelist,
    save_edgelist,
    shortest_path_length,
    all_pairs_shortest_path_length,
)
from .algorithms import (
    BaseAlgorithm,
    SingleDiscountAlgorithm,
    DegreeDiscountAlgorithm,
    GreedyAlgorithm,
    CELFAlgorithm,
    BaseRISAlgorithm,
    IMMAlgorithm,
    TIMAlgorithm,
    TIMPlusAlgorithm,
    OPIMAlgorithm,
    OPIMCAlgorithm,
    IMInfectorAlgorithm,
    SIMBAAlgorithm,
    HIMAlgorithm,
    HyRESAlgorithm,
)
from .evaluation import (
    kendall_tau,
    spearman_correlation,
    monotonicity_score,
    ranking_distance,
    ranking_stability,
    average_shortest_distance,
    top_k_accuracy,
    top_k_overlap,
    neighbor_coverage,
    degree_statistics,
    degree_distribution,
    mean_centrality,
    seed_overlap,
    seed_diversity,
    weight_statistics,
    clustering_coefficient,
    distribution_entropy,
    local_clustering,
    reachability,
)

from .timing import (
    measure_time,
    AlgorithmTimer,
    measure_runtime,
    measure_runtime_multiple_runs,
    compare_algorithms_runtime,
)

from .weights import WeightManager, WEIGHTS_CONFIG

from .embedding import Node2Vec, DeepWalk, Struc2Vec, Inf2Vec
from .visualization import plot_graph, plot_diffusion

__all__ = [
    'graph',
    'diffusion_model',
    'utils',
    'algorithms',
    'evaluation',
    'timing',
    'weights',
    'embedding',
    'visualization',
    'random',
    'IMGraph',
    'IndependentCascadeModel',
    'LinearThresholdModel',
    'SusceptibleInfectedModel',
    'SusceptibleInfectedRecoveredModel',
    'BaseCallbackDiffusionModel',
    'BaseMultiprocessDiffusionModel',
    'renumber_edges',
    'to_networkx',
    'to_igraph',
    'to_scipy_sparse',
    'to_pyg',
    'from_networkx',
    'from_igraph',
    'from_scipy_sparse',
    'from_pyg',
    'load_edgelist',
    'save_edgelist',
    'shortest_path_length',
    'all_pairs_shortest_path_length',
    'BaseAlgorithm',
    'SingleDiscountAlgorithm',
    'DegreeDiscountAlgorithm',
    'GreedyAlgorithm',
    'CELFAlgorithm',
    'BaseRISAlgorithm',
    'IMMAlgorithm',
    'TIMAlgorithm',
    'TIMPlusAlgorithm',
    'OPIMAlgorithm',
    'OPIMCAlgorithm',
    'IMInfectorAlgorithm',
    'SIMBAAlgorithm',
    'HIMAlgorithm',
    'HyRESAlgorithm',
    'kendall_tau',
    'spearman_correlation',
    'monotonicity_score',
    'ranking_distance',
    'ranking_stability',
    'average_shortest_distance',
    'top_k_accuracy',
    'top_k_overlap',
    'neighbor_coverage',
    'degree_statistics',
    'degree_distribution',
    'mean_centrality',
    'seed_overlap',
    'seed_diversity',
    'weight_statistics',
    'clustering_coefficient',
    'distribution_entropy',
    'local_clustering',
    'reachability',
    'measure_time',
    'AlgorithmTimer',
    'measure_runtime',
    'measure_runtime_multiple_runs',
    'compare_algorithms_runtime',
    'WeightManager',
    'WEIGHTS_CONFIG',
    'Node2Vec',
    'DeepWalk',
    'Struc2Vec',
    'Inf2Vec',
    'plot_graph',
    'plot_diffusion',
]
