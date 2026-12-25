"""Deep learning influence maximization algorithms module.

This module contains pure deep learning algorithms (non-reinforcement learning).
Deep reinforcement learning algorithms have been moved to the reinforcement_learning.deep module.
"""

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import torch_geometric
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False

try:
    import torch_scatter
    TORCH_SCATTER_AVAILABLE = True
except ImportError:
    TORCH_SCATTER_AVAILABLE = False

DEEP_LEARNING_AVAILABLE = TORCH_AVAILABLE and TORCH_GEOMETRIC_AVAILABLE
DEEP_REINFORCEMENT_LEARNING_AVAILABLE = DEEP_LEARNING_AVAILABLE and TORCH_SCATTER_AVAILABLE

try:
    from .base_dl import BaseDLAlgorithm
except ImportError:
    BaseDLAlgorithm = None

from .iminfector import IMInfectorAlgorithm

try:
    from .simba import SIMBAAlgorithm
except ImportError:
    SIMBAAlgorithm = None

try:
    from .him import HIMAlgorithm
except ImportError:
    HIMAlgorithm = None

try:
    from .hyres import HyRESAlgorithm
except ImportError:
    HyRESAlgorithm = None

__all__ = ['BaseDLAlgorithm', 'IMInfectorAlgorithm', 'SIMBAAlgorithm', 'HIMAlgorithm', 'HyRESAlgorithm']
