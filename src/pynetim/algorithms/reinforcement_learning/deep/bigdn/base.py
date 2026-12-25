"""Base class for BiGDN deep reinforcement learning algorithms."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Set, TYPE_CHECKING

import torch

from ..base_drl import BaseDRLAlgorithm
from .agent import get_q_net_input
from .....weights import WeightManager

if TYPE_CHECKING:
    from .....graph import IMGraph


class BiGDNBaseAlgorithm(BaseDRLAlgorithm):
    """Base class for BiGDN series algorithms.

    Provides common seed selection logic for BiGDN and BiGDNS.

    Attributes:
        num_features: Feature dimension.
        verbose: Whether to output detailed information.
        agent: Agent object.
    """

    _weights_filename: str = None

    def __init__(
        self,
        graph: 'IMGraph',
        num_features: int = 64,
        verbose: bool = False,
        **kwargs
    ):
        """Initialize the BiGDN base class.

        Args:
            graph: Input graph object.
            num_features: Feature dimension, defaults to 64.
            verbose: Whether to output detailed information, defaults to False.
            **kwargs: Additional parameters passed to the parent class.
        """
        super().__init__(graph, **kwargs)
        self.num_features = num_features
        self.verbose = verbose

    def _prepare_inference(self):
        """Prepare the inference environment."""
        self.agent.q_net.eval()

    def _init_state(self) -> List[int]:
        """Initialize the state.

        Returns:
            List[int]: Initial state vector (all zeros).
        """
        return [0] * self.graph.num_nodes

    def _compute_q_values(self, state: List[int]) -> torch.Tensor:
        """Compute Q values.

        Args:
            state: Current state vector.

        Returns:
            torch.Tensor: Q values of each node.
        """
        state_tensor = torch.tensor(state, dtype=torch.float, device=self.device)
        data = get_q_net_input([self.graph], self.num_features, self.device)
        return self.agent.q_net(data.x, data.edge_index, data.edge_weight, data.batch, state_tensor)

    def _update_state(self, state: List[int], node: int) -> List[int]:
        """Update the state.

        Args:
            state: Current state vector.
            node: Newly selected node.

        Returns:
            List[int]: Updated state vector.
        """
        state[node] = 1
        return state

    def _mask_selected(self, q_values: torch.Tensor, state: List[int]) -> torch.Tensor:
        """Mask the Q values of selected nodes.

        Args:
            q_values: Q value tensor.
            state: Current state vector.

        Returns:
            torch.Tensor: Masked Q values.
        """
        for i, s in enumerate(state):
            if s == 1:
                q_values[i] = -1e10
        return q_values

    def _select_iterative(self, k: int, state) -> List[int]:
        """Iteratively select nodes (with verbose output).

        Args:
            k: Number of seed nodes.
            state: Initial state.

        Returns:
            List[int]: List of seed nodes in selection order.
        """
        n = self.graph.num_nodes
        if k <= 0 or n <= 0:
            return []
        k = min(k, n)
        selected: List[int] = []

        for _ in range(k):
            q_values = self._compute_q_values(state)
            q_values = self._mask_selected(q_values, state)

            best_node = torch.argmax(q_values).item()
            selected.append(best_node)
            state = self._update_state(state, best_node)

            if self.verbose:
                print(f"Selected node {best_node}, Q-value: {q_values[best_node].item():.4f}")

        return selected

    def _get_weights_path(self) -> Path:
        """Get the weights file path.

        Returns:
            Path: Path to the weights file.
        """
        return Path(__file__).parent / "weights" / self._weights_filename

    def _load_weights(self):
        """Load pretrained weights.

        Raises:
            FileNotFoundError: Raised when the weights file does not exist.
        """
        weights_path = WeightManager.get_weights_path(
            self._weights_filename,
            verbose=self.verbose
        )
        self.agent.q_net.load_state_dict(
            torch.load(weights_path, map_location=self.device, weights_only=True)
        )
        self.agent.target_q_net.load_state_dict(self.agent.q_net.state_dict())
        if self.verbose:
            print(f"Loaded weights from {weights_path}")

    def _load_weights_from_path(self, weights_path: str):
        """Load weights from the specified path.

        Args:
            weights_path: Path to the weights file.

        Raises:
            FileNotFoundError: Raised when the weights file does not exist.
        """
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Weights file not found: {path}\n"
                "Please download the pretrained weights or set pretrained=False"
            )
        self.agent.q_net.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )
        self.agent.target_q_net.load_state_dict(self.agent.q_net.state_dict())
        if self.verbose:
            print(f"Loaded weights from {path}")
