"""GATSH: Graph Attention Network with Structural Holes for Influence Maximization.

Based on: "Social Network Influence Maximization Based on Graph Attention Mechanisms"
ICETIS 2024

Note: This algorithm uses GAT's attention weights without training,
so it is classified as a heuristic algorithm rather than deep learning.
"""

from __future__ import annotations

from typing import Set, TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import to_undirected

from ..base_algorithm import BaseAlgorithm

if TYPE_CHECKING:
    from ...graph import IMGraph


class GATSHModel(nn.Module):
    """GATSH model.

    An influence maximization model combining graph attention networks and
    structural holes theory.

    Args:
        in_dim: Input feature dimension.
        hidden_dim: Hidden layer dimension, defaults to 64.
        out_dim: Output feature dimension, defaults to 64.
        heads: Number of attention heads, defaults to 8.
        dropout: Dropout probability, defaults to 0.6.

    Example:
        >>> model = GATSHModel(in_dim=64, hidden_dim=64, out_dim=64)
        >>> node_scores, attention = model(x, edge_index)
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 64,
        heads: int = 8,
        dropout: float = 0.6
    ):
        if isinstance(in_dim, bool) or not isinstance(in_dim, int) or in_dim <= 0:
            raise ValueError("in_dim must be a positive integer")
        for name, value in (("hidden_dim", hidden_dim), ("out_dim", out_dim), ("heads", heads)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout <= 1:
            raise ValueError("dropout must be in the range [0, 1]")
        super().__init__()
        self.dropout = dropout

        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, out_dim, heads=1, concat=False, dropout=dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple:
        """Forward pass.

        Args:
            x: Node feature matrix.
            edge_index: Edge index.

        Returns:
            tuple: (Node influence scores, attention weights).
        """
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)

        x = F.dropout(x, p=self.dropout, training=self.training)
        x, attention = self.conv2(x, edge_index, return_attention_weights=True)

        node_scores = torch.norm(x, p=2, dim=-1)

        return node_scores, attention


class GATSHAlgorithm(BaseAlgorithm):
    """Influence maximization algorithm based on graph attention networks and structural holes.

    This algorithm combines graph attention network (GAT) and structural holes theory
    to evaluate node influence. It uses GAT to learn node feature representations
    and then computes constraint coefficients for nodes based on attention weights.
    The smaller the constraint coefficient, the more likely a node is to be a
    structural hole node, and the greater its influence.

    Note: This algorithm uses GAT attention weights without training, so it is classified as a heuristic algorithm.

    Attributes:
        hidden_dim: Hidden layer dimension.
        out_dim: Output feature dimension.
        heads: Number of attention heads.
        dropout: Dropout probability.
        device: Compute device.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import GATSHAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = GATSHAlgorithm(graph, hidden_dim=64, heads=8)
        >>> seeds = algo.run(k=10)

    References:
        Zhang, X., & Xie, W. (2024). Social Network Influence Maximization Based on
        Graph Attention Mechanisms. ICETIS 2024.
    """

    def __init__(
        self,
        graph: 'IMGraph',
        hidden_dim: int = 64,
        out_dim: int = 64,
        heads: int = 8,
        dropout: float = 0.6,
        device: str = 'auto',
        diffusion_model: str = None,
        random_seed: int = None,
    ):
        """Initialize the GATSH algorithm.

        Args:
            graph: Input graph object.
            hidden_dim: Hidden layer dimension, defaults to 64.
            out_dim: Output feature dimension, defaults to 64.
            heads: Number of attention heads, defaults to 8.
            dropout: Dropout probability, defaults to 0.6.
            device: Compute device, supports 'auto', 'cpu', 'cuda', defaults to 'auto'.
            diffusion_model: Name of the diffusion model, supports 'IC' or 'LT', defaults to None.
            random_seed: Random seed for model parameter initialization, defaults to None.
        """
        super().__init__(graph, diffusion_model)

        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.heads = heads
        self.dropout = dropout
        self.random_seed = random_seed

        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        if random_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(random_seed)
                self._build_model()
        else:
            self._build_model()

    def _build_model(self):
        """Build the model."""
        in_dim = self._get_node_features().shape[1]

        self.model = GATSHModel(
            in_dim=in_dim,
            hidden_dim=self.hidden_dim,
            out_dim=self.out_dim,
            heads=self.heads,
            dropout=self.dropout
        ).to(self.device)

    def _get_node_features(self) -> torch.Tensor:
        """Get node features.

        Uses structural features such as degree and average neighbor degree as
        initial node features.

        Returns:
            torch.Tensor: Node feature matrix.
        """
        num_nodes = self.graph.num_nodes
        if num_nodes == 0:
            return torch.empty((0, 8), dtype=torch.float32)

        degrees = torch.tensor(
            [self.graph.out_degree(i) for i in range(num_nodes)],
            dtype=torch.float32
        )

        in_degrees = torch.tensor(
            [self.graph.in_degree(i) for i in range(num_nodes)],
            dtype=torch.float32
        )

        features = torch.stack([
            degrees,
            in_degrees,
            degrees / (degrees.max() + 1e-8),
            in_degrees / (in_degrees.max() + 1e-8),
            torch.log1p(degrees),
            torch.log1p(in_degrees),
            torch.ones(num_nodes),
            torch.log1p(degrees + in_degrees),
        ], dim=1)

        features = (features - features.mean(dim=0)) / (features.std(dim=0) + 1e-8)

        return features

    def _get_edge_index(self) -> torch.Tensor:
        """Get edge index.

        Returns:
            torch.Tensor: Edge index with shape [2, num_edges].
        """
        edges = []
        for u in range(self.graph.num_nodes):
            for v in self.graph.out_neighbors(u):
                edges.append([u, v])

        if len(edges) == 0:
            return torch.empty((2, 0), dtype=torch.long, device=self.device)

        edge_index = torch.tensor(edges, dtype=torch.long).t()

        edge_index = to_undirected(edge_index, num_nodes=self.graph.num_nodes)

        return edge_index.to(self.device)

    def _compute_constraint_coefficients(
        self,
        attention_weights: torch.Tensor,
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """Compute constraint coefficients for nodes.

        The smaller the constraint coefficient, the more likely a node is to be a
        structural hole node, and the greater its influence.

        Formula: GATSH(i) = Σ_{j∈F(i)} (a_ij * Σ_{q∈Φ(i,j)} a_iq * a_qj)

        Args:
            attention_weights: Attention weights with shape [num_edges, 1].
            edge_index: Edge index with shape [2, num_edges].

        Returns:
            torch.Tensor: Constraint coefficient of each node.
        """
        num_nodes = self.graph.num_nodes
        device = attention_weights.device
        attention_weights = attention_weights.reshape(-1).to(device)
        edge_index = edge_index.long().to(device)

        adj_attention = torch.zeros((num_nodes, num_nodes), device=device)
        if attention_weights.numel() > 0 and edge_index.numel() > 0:
            adj_attention[edge_index[0], edge_index[1]] = attention_weights

        row_sum = adj_attention.sum(dim=1, keepdim=True)
        adj_attention_norm = adj_attention / (row_sum + 1e-8)

        constraint = torch.zeros(num_nodes, device=device)

        for i in range(num_nodes):
            neighbors_i = (adj_attention_norm[i] > 0).nonzero(as_tuple=True)[0]

            if len(neighbors_i) == 0:
                constraint[i] = 1.0
                continue

            for j in neighbors_i:
                a_ij = adj_attention_norm[i, j]

                neighbors_j = (adj_attention_norm[j] > 0).nonzero(as_tuple=True)[0]
                common_neighbors = (
                    set(neighbors_i.detach().cpu().tolist())
                    & set(neighbors_j.detach().cpu().tolist())
                )

                inner_sum = 0.0
                for q in common_neighbors:
                    if q != i and q != j:
                        a_iq = adj_attention_norm[i, q]
                        a_qj = adj_attention_norm[q, j]
                        inner_sum += (a_iq * a_qj).item()

                constraint[i] += a_ij.item() * (a_ij.item() + inner_sum)

        return constraint

    @torch.no_grad()
    def run(self, k: int) -> Set[int]:
        """Run the algorithm to select seed nodes.

        Args:
            k: Number of seed nodes.

        Returns:
            set: Set of selected seed nodes.
        """
        if k <= 0 or self.graph.num_nodes <= 0:
            self.seeds = []
            return set()
        k = min(k, self.graph.num_nodes)

        self.model.eval()

        x = self._get_node_features().to(self.device)
        edge_index = self._get_edge_index()

        node_scores, attention = self.model(x, edge_index)

        attention_edge_index, attention_weights = attention

        if attention_weights.dim() > 1:
            attention_weights = attention_weights.mean(dim=-1)

        constraint = self._compute_constraint_coefficients(
            attention_weights,
            attention_edge_index
        )

        _, indices = torch.topk(constraint, k, largest=False)

        seed_list = indices.detach().cpu().tolist()
        self.seeds = seed_list
        return set(seed_list)
