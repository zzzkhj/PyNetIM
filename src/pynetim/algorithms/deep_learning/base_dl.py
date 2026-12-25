"""Base class for deep learning influence maximization algorithms."""

from __future__ import annotations

import os
from typing import Optional, TYPE_CHECKING

import torch

from ..base_algorithm import BaseAlgorithm

if TYPE_CHECKING:
    from ...graph import IMGraph


class BaseDLAlgorithm(BaseAlgorithm):
    """Base class for deep learning influence maximization algorithms.

    Provides a foundational framework for deep learning algorithms, including
    device management and weight loading functionality.

    Attributes:
        device: Compute device (CPU/GPU).
        model: Neural network model.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import ToupleGDDAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = ToupleGDDAlgorithm(graph, pretrained=True)
        >>> seeds = algo.run(k=10)
    """

    _weights_filename: str = None

    def __init__(
        self,
        graph: 'IMGraph',
        pretrained: bool = True,
        weights_path: Optional[str] = None,
        device: str = 'auto',
        diffusion_model: str = None
    ):
        """Initialize the base deep learning algorithm.

        Args:
            graph: Input graph object.
            pretrained: Whether to use pretrained weights, defaults to True.
            weights_path: Local weights path, takes precedence over pretrained.
            device: Compute device, supports 'auto', 'cpu', 'cuda', defaults to 'auto'.
            diffusion_model: Name of the diffusion model, supports 'IC' or 'LT', defaults to None.
        """
        super().__init__(graph, diffusion_model)
        self.device = self._get_device(device)
        self._node_embed = None
        self.model = None

    def _get_device(self, device: str) -> torch.device:
        """Get the compute device.

        Args:
            device: Device string, supports 'auto', 'cpu', 'cuda'.

        Returns:
            torch.device: Compute device object.
        """
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(device)

    def _load_weights(self, weights_path: Optional[str] = None):
        """Load model weights.

        Args:
            weights_path: Path to the weights file.

        Raises:
            FileNotFoundError: Raised when the weights file does not exist.
            NotImplementedError: Raised when a subclass does not implement this method.
        """
        raise NotImplementedError

    def _get_weights_path(self, weights_path: Optional[str] = None) -> str:
        """Get the weights file path.

        Args:
            weights_path: Weights path specified by the user.

        Returns:
            str: Path to the weights file.

        Raises:
            NotImplementedError: Raised when a subclass does not set _weights_filename.
        """
        if weights_path is not None:
            return weights_path
        if self._weights_filename is None:
            raise NotImplementedError(
                "Subclasses must set the _weights_filename attribute or override the _get_weights_path method"
            )
        return os.path.join(os.path.dirname(__file__), 'touplegdd', 'weights', self._weights_filename)
