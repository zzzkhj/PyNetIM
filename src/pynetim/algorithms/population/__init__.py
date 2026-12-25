"""Population optimization algorithms module.

Provides influence maximization algorithms based on population evolution.
"""

from .base_population import BasePopulationAlgorithm
from .sadpea import SADPEAAlgorithm

try:
    from .rlsetgwo import RLSetGWOAlgorithm
except ImportError:
    RLSetGWOAlgorithm = None

__all__ = [
    'BasePopulationAlgorithm',
    'RLSetGWOAlgorithm',
    'SADPEAAlgorithm',
]
