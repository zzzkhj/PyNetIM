"""ToupleGDD and S2V-DQN algorithm implementations."""

import os
import random
from typing import Optional, TYPE_CHECKING

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from ..base_drl import BaseDRLAlgorithm
from . import models
from .....weights import WeightManager

if TYPE_CHECKING:
    from .....graph import IMGraph


class ToupleGDDAlgorithm(BaseDRLAlgorithm):
    """ToupleGDD deep learning influence maximization algorithm.

    Selects seed nodes using a tripling gated graph neural network (Tripling GNN)
    combined with reinforcement learning.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import ToupleGDDAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = ToupleGDDAlgorithm(graph, pretrained=True)
        >>> seeds = algo.run(k=10)

    References:
        Chen, T., Yan, S., Guo, J., & Wu, W. (2024). ToupleGDD: A Fine-Designed
        Solution of Influence Maximization by Deep Reinforcement Learning.
        IEEE Transactions on Computational Social Systems.
    """

    _weights_filename = 'tripling.ckpt'

    def __init__(
        self,
        graph: 'IMGraph',
        pretrained: bool = True,
        weights_path: Optional[str] = None,
        device: str = 'auto',
        use_pdw: bool = True,
        pdw_epochs: int = 30,
        **kwargs
    ):
        """Initialize the ToupleGDD algorithm.

        Args:
            graph: Input graph object.
            pretrained: Whether to use pretrained weights, defaults to True.
            weights_path: Local weights path, takes precedence over pretrained.
            device: Compute device, supports 'auto', 'cpu', 'cuda', defaults to 'auto'.
            use_pdw: Whether to use the paper's PDW (local/global influence context) to learn initial node embeddings,
                defaults to True (consistent with the trainer).
                - True: Use the PDW model to learn node embeddings (slower).
                - False: Use randomly initialized embedding vectors (faster).
            pdw_epochs: Number of PDW training epochs, defaults to 30.
                Only effective when use_pdw=True.
            **kwargs: Additional parameters passed to the parent class, including:
                - diffusion_model: Name of the diffusion model, supports 'IC' or 'LT'
        """
        super().__init__(graph, pretrained, weights_path, device, **kwargs)

        self.use_pdw = use_pdw
        self.pdw_epochs = pdw_epochs
        self.embed_dim = 50

        self.model = models.Tripling(
            embed_dim=self.embed_dim,
            sgate_l1_dim=128,
            tgate_l1_dim=128,
            T=3,
            hidden_dims=[50, 50, 50],
            w_scale=0.01
        ).to(self.device)

        if pretrained or weights_path:
            self._load_weights(weights_path)

        self.model.eval()

    def _load_weights(self, weights_path: Optional[str] = None):
        if weights_path is not None:
            weights_file = weights_path
        else:
            weights_file = WeightManager.get_weights_path(
                self._weights_filename,
                verbose=False
            )

        if not os.path.exists(weights_file):
            raise FileNotFoundError(
                f"Weights file not found: {weights_file}\n"
                "Please download the pretrained weights or set pretrained=False"
            )
        self.model.load_state_dict(torch.load(weights_file, map_location=self.device, weights_only=True))

    def _setup_graph_input(self, state: torch.Tensor) -> Data:
        node_embed = self._get_init_node_embed().detach().cpu().float()
        state_cpu = state.detach().cpu().float().unsqueeze(dim=1)
        x = torch.cat((node_embed, state_cpu), dim=-1)

        return Data(x=x, edge_index=self._cached_edge_index, edge_weight=self._cached_edge_weight)

    def _get_init_node_embed(self) -> torch.Tensor:
        if self._node_embed is None:
            if self.use_pdw:
                self._node_embed = models.get_init_node_embed(self.graph, self.pdw_epochs, self.device)
            else:
                self._node_embed = torch.randn(self.graph.num_nodes, self.embed_dim * 2, device=self.device)
        return self._node_embed

    def _prepare_inference(self):
        """Prepare the inference environment.

        Caches the graph structure (edge_index, edge_weight) to avoid rebuilding
        it on every inference.
        """
        self.model.eval()
        edges = list(self.graph.edges.keys())
        if edges:
            self._cached_edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            self._cached_edge_index = torch.zeros((2, 0), dtype=torch.long)
        self._cached_edge_weight = torch.tensor(
            [self.graph.edges[e] for e in edges], dtype=torch.float
        )

    def _init_state(self) -> torch.Tensor:
        """Initialize the state.

        Returns:
            torch.Tensor: Initial state vector (all zeros).
        """
        return torch.zeros(self.graph.num_nodes, dtype=torch.long, device=self.device)

    def _compute_q_values(self, state: torch.Tensor) -> torch.Tensor:
        """Compute Q values.

        Args:
            state: Current state vector.

        Returns:
            torch.Tensor: Q values of each node.
        """
        graph_input = self._setup_graph_input(state)
        loader = DataLoader([graph_input], batch_size=1, shuffle=False)
        for batch in loader:
            batch = batch.to(self.device)
            return self.model(batch).reshape(-1)

    def _update_state(self, state: torch.Tensor, node: int) -> torch.Tensor:
        """Update the state.

        Args:
            state: Current state vector.
            node: Newly selected node.

        Returns:
            torch.Tensor: Updated state vector.
        """
        state[node] = 1
        return state

    def _mask_selected(self, q_values: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Mask the Q values of selected nodes.

        Args:
            q_values: Q value tensor.
            state: Current state vector.

        Returns:
            torch.Tensor: Masked Q values.
        """
        mask = (state.reshape(-1) == 1).to(q_values.device)
        return q_values.masked_fill(mask, -1e10)


class S2VDQNAlgorithm(BaseDRLAlgorithm):
    """S2V-DQN deep learning influence maximization algorithm.

    Selects seed nodes using a Structure2Vec graph neural network combined with
    DQN reinforcement learning.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import S2VDQNAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = S2VDQNAlgorithm(graph, pretrained=True)
        >>> seeds = algo.run(k=10)

    References:
        Dai, H., Khalil, E. B., Zhang, Y., Dilkina, B., & Song, L. (2017).
        Learning Combinatorial Optimization Algorithms over Graphs.
        Advances in Neural Information Processing Systems (NeurIPS).
    """

    _weights_filename = 's2vdqn.ckpt'

    def __init__(
        self,
        graph: 'IMGraph',
        pretrained: bool = True,
        weights_path: Optional[str] = None,
        device: str = 'auto'
    ):
        """Initialize the S2V-DQN algorithm.

        Args:
            graph: Input graph object.
            pretrained: Whether to use pretrained weights, defaults to True.
            weights_path: Local weights path, takes precedence over pretrained.
            device: Compute device, supports 'auto', 'cpu', 'cuda', defaults to 'auto'.
        """
        super().__init__(graph, pretrained, weights_path, device)

        self.node_dim = 2
        self.edge_dim = 4

        self.model = models.S2V_DQN(
            reg_hidden=32,
            embed_dim=64,
            node_dim=self.node_dim,
            edge_dim=self.edge_dim,
            T=3,
            w_scale=0.01,
            avg=False
        ).to(self.device)

        if pretrained or weights_path:
            self._load_weights(weights_path)

        self.model.eval()

    def _load_weights(self, weights_path: Optional[str] = None):
        if weights_path is not None:
            weights_file = weights_path
        else:
            weights_file = WeightManager.get_weights_path(
                self._weights_filename,
                verbose=False
            )

        if not os.path.exists(weights_file):
            raise FileNotFoundError(
                f"Weights file not found: {weights_file}\n"
                "Please download the pretrained weights or set pretrained=False"
            )
        self.model.load_state_dict(torch.load(weights_file, map_location=self.device, weights_only=True))

    def _setup_graph_input(self, state: torch.Tensor) -> Data:
        state_cpu = state.detach().cpu().float()
        x = self._cached_x.clone()
        x[:, 1] = 1 - state_cpu

        edge_attr = self._cached_edge_attr.clone()
        if self._cached_edge_index.size(1) > 0:
            edge_attr[:, 0] = state_cpu[self._cached_edge_index[0]]
            edge_attr[:, 2] = torch.abs(
                state_cpu[self._cached_edge_index[0]] - state_cpu[self._cached_edge_index[1]]
            )

        return Data(x=x, edge_index=self._cached_edge_index, edge_attr=edge_attr)

    def _prepare_inference(self):
        """Prepare the inference environment.

        Caches the graph structure (edge_index, edge_attr base, x base) to avoid
        rebuilding invariant parts on every inference.
        """
        self.model.eval()

        edges = list(self.graph.edges.keys())
        if edges:
            self._cached_edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            self._cached_edge_index = torch.zeros((2, 0), dtype=torch.long)

        self._cached_x = torch.ones(self.graph.num_nodes, self.node_dim)

        self._cached_edge_attr = torch.ones(len(edges), self.edge_dim)
        if edges:
            edge_weights = torch.tensor([self.graph.edges[e] for e in edges], dtype=torch.float)
            self._cached_edge_attr[:, 1] = edge_weights

    def _init_state(self) -> torch.Tensor:
        """Initialize the state.

        Returns:
            torch.Tensor: Initial state vector (all zeros).
        """
        return torch.zeros(self.graph.num_nodes, dtype=torch.long, device=self.device)

    def _compute_q_values(self, state: torch.Tensor) -> torch.Tensor:
        """Compute Q values.

        Args:
            state: Current state vector.

        Returns:
            torch.Tensor: Q values of each node.
        """
        graph_input = self._setup_graph_input(state)
        loader = DataLoader([graph_input], batch_size=1, shuffle=False)
        for batch in loader:
            batch = batch.to(self.device)
            return self.model(batch).reshape(-1)

    def _update_state(self, state: torch.Tensor, node: int) -> torch.Tensor:
        """Update the state.

        Args:
            state: Current state vector.
            node: Newly selected node.

        Returns:
            torch.Tensor: Updated state vector.
        """
        state[node] = 1
        return state

    def _mask_selected(self, q_values: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Mask the Q values of selected nodes.

        Args:
            q_values: Q value tensor.
            state: Current state vector.

        Returns:
            torch.Tensor: Masked Q values.
        """
        mask = (state.reshape(-1) == 1).to(q_values.device)
        return q_values.masked_fill(mask, -1e10)
