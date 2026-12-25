"""Base class for deep reinforcement learning influence maximization algorithms."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Set, TYPE_CHECKING

import torch

from ..base_rl import BaseRLAlgorithm

if TYPE_CHECKING:
    from ...graph import IMGraph


class BaseDRLAlgorithm(BaseRLAlgorithm):
    """Base class for deep reinforcement learning influence maximization algorithms.

    Provides a common seed selection framework for DQN-based algorithms.

    Subclasses need to implement:
        - _prepare_inference(): Prepare the inference environment
        - _init_state(): Initialize the state
        - _compute_q_values(state): Compute Q values
        - _update_state(state, node): Update the state
        - _mask_selected(q_values, state): Mask selected nodes

    Attributes:
        device: Compute device.
        pretrained: Whether to use pretrained weights.
        weights_path: Local weights path.

    Example:
        >>> class MyDRLAlgo(BaseDRLAlgorithm):
        ...     def _init_state(self):
        ...         return torch.zeros(self.graph.num_nodes)
        ...     def _compute_q_values(self, state):
        ...         return self.model(state)
        ...     # ... other methods
    """

    _weights_filename: str = None

    def __init__(
        self,
        graph: 'IMGraph',
        pretrained: bool = True,
        weights_path: Optional[str] = None,
        device: str = 'auto',
        diffusion_model: str = 'IC',
        mc_rounds: int = 100,
        **kwargs
    ):
        """Initialize the base deep reinforcement learning algorithm.

        Args:
            graph: Input graph object.
            pretrained: Whether to use pretrained weights, defaults to True.
            weights_path: Local weights path, takes precedence over pretrained.
            device: Compute device, supports 'auto', 'cpu', 'cuda', defaults to 'auto'.
            diffusion_model: Name of the diffusion model, supports 'IC' or 'LT', defaults to 'IC'.
            mc_rounds: Number of Monte Carlo simulation rounds, defaults to 100.
            **kwargs: Additional parameters passed to the parent class.
        """
        super().__init__(graph, diffusion_model=diffusion_model, mc_rounds=mc_rounds, **kwargs)

        self.device = self._get_device(device)
        self.pretrained = pretrained
        self.weights_path = weights_path
        self._node_embed = None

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

    def _get_weights_path(self, weights_path: Optional[str] = None) -> Path:
        """Get the weights file path.

        Args:
            weights_path: Weights path specified by the user.

        Returns:
            Path: Path to the weights file.
        """
        if weights_path is not None:
            return Path(weights_path)

        if self._weights_filename is None:
            raise ValueError("Subclasses must define _weights_filename")

        return Path(__file__).parent / 'touplegdd' / 'weights' / self._weights_filename

    @torch.no_grad()
    def run(self, k: int, use_topk: bool = False) -> Set[int]:
        """Run the algorithm to select seed nodes.

        Args:
            k: Number of seed nodes.
            use_topk: Whether to use the top-k selection strategy.
                - True: Select top-k nodes all at once.
                - False: Iterative selection, updating the state after selecting each node.

        Returns:
            Set[int]: Set of selected seed nodes.
        """
        n = self.graph.num_nodes
        if k <= 0 or n <= 0:
            self.seeds = []
            return set()
        k = min(k, n)

        self._prepare_inference()
        state = self._init_state()

        if use_topk:
            self.seeds = self._select_topk(k, state)
        else:
            self.seeds = self._select_iterative(k, state)

        return set(self.seeds)

    def _prepare_inference(self):
        """Prepare the inference environment (subclasses may override)."""
        pass

    def _init_state(self):
        """Initialize the state.

        Returns:
            Any: State object (concrete type determined by the subclass).
        """
        raise NotImplementedError("Subclasses must implement the _init_state method")

    def _compute_q_values(self, state) -> torch.Tensor:
        """Compute Q values.

        Args:
            state: Current state.

        Returns:
            torch.Tensor: Q values of each node.
        """
        raise NotImplementedError("Subclasses must implement the _compute_q_values method")

    def _update_state(self, state, node: int):
        """Update the state.

        Args:
            state: Current state.
            node: Newly selected node.

        Returns:
            Any: Updated state.
        """
        raise NotImplementedError("Subclasses must implement the _update_state method")

    def _mask_selected(self, q_values: torch.Tensor, state) -> torch.Tensor:
        """Mask the Q values of selected nodes.

        Args:
            q_values: Q value tensor.
            state: Current state.

        Returns:
            torch.Tensor: Masked Q values.
        """
        raise NotImplementedError("Subclasses must implement the _mask_selected method")

    def _select_topk(self, k: int, state) -> List[int]:
        """Select top-k nodes all at once.

        Args:
            k: Number of seed nodes.
            state: Initial state.

        Returns:
            List[int]: List of seed nodes sorted by score in descending order.
        """
        q_values = self._compute_q_values(state).reshape(-1)
        k = min(k, q_values.numel())
        _, indices = torch.topk(q_values, k)
        return indices.tolist()

    def _select_iterative(self, k: int, state) -> List[int]:
        """Iteratively select nodes.

        Args:
            k: Number of seed nodes.
            state: Initial state.

        Returns:
            List[int]: List of seed nodes in selection order.
        """
        selected: List[int] = []

        for _ in range(k):
            q_values = self._compute_q_values(state)
            q_values = self._mask_selected(q_values, state)

            best_node = torch.argmax(q_values).item()
            selected.append(best_node)
            state = self._update_state(state, best_node)

        return selected
