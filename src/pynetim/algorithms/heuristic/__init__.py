"""Heuristic influence maximization algorithms module.

Contains various heuristic algorithms based on centrality and discounting.
"""

from .centrality import (
    DegreeCentralityAlgorithm,
    PageRankAlgorithm,
    KShellDecompositionAlgorithm,
    BetweennessCentralityAlgorithm,
    ClosenessCentralityAlgorithm,
    EigenvectorCentralityAlgorithm,
)

from .discount import (
    SingleDiscountAlgorithm,
    DegreeDiscountAlgorithm,
)

from .vote import (
    VoteRankAlgorithm,
)

try:
    from .gatsh import GATSHAlgorithm
except ImportError:
    GATSHAlgorithm = None

__all__ = [
    'DegreeCentralityAlgorithm',
    'PageRankAlgorithm',
    'VoteRankAlgorithm',
    'KShellDecompositionAlgorithm',
    'BetweennessCentralityAlgorithm',
    'ClosenessCentralityAlgorithm',
    'EigenvectorCentralityAlgorithm',
    'SingleDiscountAlgorithm',
    'DegreeDiscountAlgorithm',
    'GATSHAlgorithm',
]
