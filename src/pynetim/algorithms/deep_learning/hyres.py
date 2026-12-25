"""HyRES influence maximization algorithm."""

from __future__ import annotations

import copy
import math
import os
import random
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATConv, GCNConv, GINConv, SAGEConv, TransformerConv
    from torch_geometric.utils import add_random_edge, dropout_edge
except ImportError as exc:  # pragma: no cover - handled uniformly by the deep_learning package
    raise ImportError(
        "HyRESAlgorithm requires torch-geometric; please install it using 'pip install pynetim[deep-learning]'."
    ) from exc

from .base_dl import BaseDLAlgorithm

if TYPE_CHECKING:
    from ...graph import IMGraph


def _normalize_minmax(values: torch.Tensor) -> torch.Tensor:
    """Min-max normalize a tensor as in the official HyRES implementation."""
    return (values - values.min()) / (values.max() - values.min() + 1e-9)


def _l2_normalize(values: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L2 normalize vectors along the last dimension."""
    return values / values.norm(dim=-1, keepdim=True).clamp_min(eps)


def _neighbor_mean(
    z: torch.Tensor,
    edge_index: torch.Tensor,
    add_self: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute degree-weighted neighbor means and neighbor counts."""
    num_nodes = z.shape[0]
    row, col = edge_index
    degree = torch.bincount(row, minlength=num_nodes).float()
    degree_weight = _normalize_minmax(degree)
    acc = torch.zeros_like(z)
    count = torch.zeros((num_nodes, 1), dtype=z.dtype, device=z.device)
    if row.numel() > 0:
        acc.index_add_(0, row, degree_weight[col].view(-1, 1) * z[col])
        count.index_add_(
            0,
            row,
            torch.ones((row.shape[0], 1), dtype=z.dtype, device=z.device),
        )
    if add_self:
        acc = acc + z
        count = count + 1.0
    return acc / (count + 1e-9), count


def _align_unif_loss(
    z: torch.Tensor,
    edge_index: torch.Tensor,
    alpha: float,
    neighbor_order: int = 1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute the alignment and uniformity loss used by HyRES pretraining."""
    num_nodes = z.shape[0]
    nb_mean = z
    nb_count = torch.zeros((num_nodes, 1), dtype=z.dtype, device=z.device)
    for _ in range(neighbor_order):
        nb_mean, nb_count = _neighbor_mean(nb_mean, edge_index, add_self=True)
        nb_mean = _l2_normalize(nb_mean)

    cos_sim = (z * nb_mean).sum(dim=1)
    weights = _normalize_minmax(nb_count.float())
    align_loss = (weights * (1.0 - cos_sim)).mean()

    if z.shape[0] < 100000:
        mean_z = z.mean(dim=0)
    else:
        indices = torch.randperm(z.shape[0], device=z.device)[:10000]
        mean_z = z.index_select(0, indices).mean(dim=0)
    unif_loss = (mean_z * mean_z).sum()
    loss = align_loss + alpha * unif_loss
    components = {
        "align": float(align_loss.detach().cpu()),
        "unif": float(unif_loss.detach().cpu()),
        "loss": float(loss.detach().cpu()),
    }
    return loss, components


def _compute_alpha_t(
    alpha_min: float,
    alpha_max: float,
    beta: float,
    h_target: float,
    h_proxy: float,
) -> float:
    """Compute the entropy-guided adaptive uniformity weight."""
    if h_target == 0:
        raise ValueError("h_target cannot be zero")
    normalized_diff = (h_target - h_proxy) / h_target
    sigmoid_arg = max(-50.0, min(50.0, beta * normalized_diff))
    sigmoid = 1.0 / (1.0 + math.exp(-sigmoid_arg))
    return alpha_min + (alpha_max - alpha_min) * sigmoid


class GraphEncoder(nn.Module):
    """GNN encoder used by HyRES pretraining.

    Supports ``GAT``, ``GCN``, ``SAGE``, ``Transformer``, and ``GIN`` backbones.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        gnn_variant: str = "GAT",
        num_layers: int = 1,
    ):
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be a positive integer")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer")
        if num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        variant = gnn_variant.upper()
        if variant not in ("GAT", "GCN", "SAGE", "TRANSFORMER", "GIN"):
            raise ValueError("gnn_variant must be one of 'GAT', 'GCN', 'SAGE', 'Transformer', 'GIN'")
        if variant in ("GAT", "TRANSFORMER") and (hidden_dim < 8 or hidden_dim % 8 != 0):
            raise ValueError("hidden_dim must be a positive multiple of 8 for GAT/Transformer")

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.gnn_variant = variant
        self.num_layers = int(num_layers)
        self.activation = nn.SiLU()
        self.layers = nn.ModuleList()

        if variant == "GAT":
            self.layers.append(
                GATConv(
                    input_dim,
                    hidden_dim // 8,
                    heads=8,
                    concat=True,
                    residual=True,
                )
            )
            for _ in range(num_layers - 1):
                self.layers.append(
                    GATConv(hidden_dim, hidden_dim // 8, heads=8, concat=True)
                )
        elif variant == "GCN":
            self.layers.append(GCNConv(input_dim, hidden_dim))
            for _ in range(num_layers - 1):
                self.layers.append(GCNConv(hidden_dim, hidden_dim))
        elif variant == "SAGE":
            self.layers.append(SAGEConv(input_dim, hidden_dim))
            for _ in range(num_layers - 1):
                self.layers.append(SAGEConv(hidden_dim, hidden_dim))
        elif variant == "TRANSFORMER":
            self.layers.append(
                TransformerConv(input_dim, hidden_dim // 8, heads=8, beta=False)
            )
            for _ in range(num_layers - 1):
                self.layers.append(
                    TransformerConv(hidden_dim, hidden_dim // 8, heads=8, beta=False)
                )
        else:
            self.layers.append(
                GINConv(
                    nn.Sequential(
                        nn.Linear(input_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim),
                    ),
                    eps=0.1,
                    train_eps=False,
                )
            )
            for _ in range(num_layers - 1):
                self.layers.append(
                    GINConv(
                        nn.Sequential(
                            nn.Linear(hidden_dim, hidden_dim),
                            nn.ReLU(),
                            nn.Linear(hidden_dim, hidden_dim),
                        ),
                        eps=0.1,
                        train_eps=False,
                    )
                )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Encode node features with the configured GNN backbone."""
        z = x
        outputs: List[torch.Tensor] = []
        for index, conv in enumerate(self.layers):
            h = conv(z, edge_index)
            if index > 0 and z.shape[-1] == h.shape[-1]:
                z = h + z
            else:
                z = h
            z = self.activation(z)
            outputs.append(z)
        return z, outputs


class InfluenceAnalyzer:
    """Linear-response influence analyzer operating on converged HyRES embeddings."""

    def __init__(
        self,
        h_star: torch.Tensor,
        edge_index: torch.Tensor,
        alpha: float = 0.1,
    ):
        """Initialize the analyzer.

        Args:
            h_star: Converged node embeddings with shape ``(N, d)``.
            edge_index: Graph edge index with shape ``(2, E)``.
            alpha: Uniformity weight used for the equilibrium energy.
        """
        self.h_star = h_star.detach().clone()
        self.z_star = F.normalize(self.h_star, p=2, dim=1)
        self.N, self.d = self.z_star.shape
        self.adj = edge_index
        self.alpha = float(alpha)
        self.nb_mean = self._neighbor_mean().detach().clone()
        self.grad_unif = self._get_grad_unif()
        row = edge_index[0]
        self.node_degree = torch.bincount(row, minlength=self.N).float()
        self._normalized_degree = _normalize_minmax(self.node_degree)

    def _neighbor_mean(self) -> torch.Tensor:
        row, col = self.adj
        acc = torch.zeros((self.N, self.d), dtype=self.z_star.dtype, device=self.z_star.device)
        count = torch.zeros((self.N, 1), dtype=self.z_star.dtype, device=self.z_star.device)
        if row.numel() > 0:
            acc.index_add_(0, row, self.z_star[col])
            count.index_add_(
                0,
                row,
                torch.ones((row.shape[0], 1), dtype=self.z_star.dtype, device=self.z_star.device),
            )
        nb_mean = acc / (count + 1e-9)
        return F.normalize(nb_mean, p=2, dim=1)

    def _get_grad_unif(self) -> torch.Tensor:
        z_sum = self.z_star.sum(dim=0)
        grad_unif = (2.0 * self.alpha / (self.N ** 2)) * z_sum
        return grad_unif.detach()

    def _compute_residual_force_fast(self, remove_idx: int) -> torch.Tensor:
        z = self.z_star.detach().clone()
        z_k = z[remove_idx].clone()
        neighbor_js = self.adj[0][self.adj[1] == remove_idx]
        b = torch.zeros_like(z)
        if neighbor_js.numel() > 0:
            z_neighbors = z[neighbor_js].detach().clone().requires_grad_(True)
            deg_weights = torch.maximum(
                1.0 - self._normalized_degree[neighbor_js],
                torch.tensor(0.001, dtype=self.z_star.dtype, device=self.z_star.device),
            )
            dot_prod = (z_k.unsqueeze(0) * z_neighbors).sum(dim=1)
            local_energy = -(dot_prod * deg_weights).sum()
            grads = torch.autograd.grad(local_energy, z_neighbors)[0]
            b[neighbor_js] = grads
        b = b + self.grad_unif
        b[remove_idx] = 0.0
        return b

    def _manual_hvp_structural(
        self,
        v: torch.Tensor,
        damping: float = 0.001,
        beta: float = 0.01,
    ) -> torch.Tensor:
        deg_v = self.node_degree.view(-1, 1) * v
        coeff_unif = (2.0 * self.alpha) / self.N
        mean_v = v.mean(dim=0, keepdim=True)
        result = deg_v * beta
        result = result + coeff_unif * mean_v
        result = result + damping * v
        return result

    def _cg_solver(
        self,
        b: torch.Tensor,
        max_iter: int = 20,
        tol: float = 1e-6,
        damping: float = 0.001,
        beta: float = 0.01,
    ) -> torch.Tensor:
        x = torch.zeros_like(b)
        r = b.clone()
        p = r.clone().detach()
        r_k_norm = torch.sum(r * r)
        for _ in range(max_iter):
            if not torch.isfinite(r_k_norm) or r_k_norm < tol:
                break
            ap = self._manual_hvp_structural(p, damping=damping, beta=beta)
            denominator = torch.sum(p * ap)
            if not torch.isfinite(denominator) or abs(float(denominator)) < 1e-12:
                break
            step = r_k_norm / denominator
            x = x + step * p
            r_new = r - step * ap
            r_new_norm = torch.sum(r_new * r_new)
            if not torch.isfinite(r_new_norm):
                break
            if r_k_norm == 0:
                break
            cg_beta = r_new_norm / r_k_norm
            p = r_new + cg_beta * p
            r_k_norm = r_new_norm
        return x

    def solve_influence(
        self,
        remove_node_idx: int,
        max_iter: int = 20,
        tol: float = 1e-6,
        damping: float = 0.001,
        beta: float = 0.01,
    ) -> torch.Tensor:
        """Compute global representation displacement after removing a node."""
        with torch.enable_grad():
            b = self._compute_residual_force_fast(remove_node_idx)
        with torch.no_grad():
            return self._cg_solver(
                b,
                max_iter=max_iter,
                tol=tol,
                damping=damping,
                beta=beta,
            )


class HyRESAlgorithm(BaseDLAlgorithm):
    """HyRES: hyperspherical representation equilibrium shift for influence maximization.

    HyRES pretrains a GNN encoder on the hypersphere with alignment and
    uniformity energy, then estimates each node's influence by the global
    representation displacement after removing that node (linear response
    theory solved with conjugate gradients). Seed sets are chosen by greedy
    overlap-aware selection based on node and neighbor influence scores.

    PyNetIM graphs do not carry node features by default, so degree and
    weighted-strength structural features are constructed automatically unless
    ``node_features`` is provided.

    Attributes:
        model: Trained :class:`GraphEncoder` model.
        alpha: Final uniformity weight after adaptive balancing.
        seeds: List of seeds selected by the last run.
        device: Compute device.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import HyRESAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = HyRESAlgorithm(graph, random_seed=42)
        >>> seeds = algo.run(k=10)

    References:
        Xian, Y., Li, C., Wang, H., Song, R., Xiang, Y., Huang, Y., & Yu, Z.
        (2026). HyRES: Measuring Node Influence via Hyperspherical
        Representation Equilibrium Shift. In Proceedings of the 32nd ACM SIGKDD
        Conference on Knowledge Discovery and Data Mining (KDD '26).
        DOI: 10.1145/3770855.3818047.
        Official repository: https://github.com/xianyt/HyRES
    """

    def __init__(
        self,
        graph: "IMGraph",
        device: str = "auto",
        pretrained: bool = False,
        weights_path: Optional[str] = None,
        gnn_variant: str = "GAT",
        hidden_dim: int = 32,
        num_layers: int = 1,
        epochs: int = 100,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        neighbor_order: int = 1,
        alpha_min: float = 0.0005,
        alpha_max: float = 5.0,
        alpha_beta: float = 5.0,
        h_target: float = 1.2,
        alpha_gamma: float = 0.2,
        drop_edge_p: float = 0.3,
        drop_feat_p: float = 0.1,
        add_edge_p: float = 0.1,
        patience: int = 50,
        inference_mode: str = "full",
        cg_max_iter: int = 20,
        cg_tol: float = 1e-6,
        damping: float = 0.001,
        stiffness_beta: float = 0.01,
        node_features: Optional[Sequence[Sequence[float]]] = None,
        allowed_nodes: Optional[Iterable[int]] = None,
        random_seed: Optional[int] = None,
        verbose: bool = False,
    ):
        """Initialize the HyRES algorithm.

        Args:
            graph: Input graph object.
            device: Compute device, supports ``'auto'``, ``'cpu'``, ``'cuda'``.
            pretrained: Whether to load pretrained weights; ``weights_path`` must be provided when enabled.
            weights_path: Path to the pretrained weights file.
            gnn_variant: GNN backbone, supports ``'GAT'``, ``'GCN'``, ``'SAGE'``, ``'Transformer'``, ``'GIN'``.
            hidden_dim: Hidden embedding dimension; GAT/Transformer require a positive multiple of 8.
            num_layers: Number of GNN layers, defaults to 1.
            epochs: Maximum pretraining epochs, defaults to 100.
            learning_rate: Adam learning rate, defaults to 1e-3.
            weight_decay: Adam weight decay, defaults to 1e-5.
            neighbor_order: Neighbor order in alignment loss, defaults to 1.
            alpha_min: Minimum uniformity weight, defaults to 0.0005.
            alpha_max: Maximum uniformity weight, defaults to 5.0.
            alpha_beta: Sensitivity of adaptive alpha balancing, defaults to 5.0.
            h_target: Target entropy for adaptive alpha balancing, defaults to 1.2.
            alpha_gamma: Exponential smoothing factor for alpha, defaults to 0.2.
            drop_edge_p: Edge dropping probability during augmentation, defaults to 0.3.
            drop_feat_p: Feature dropping probability during augmentation, defaults to 0.1.
            add_edge_p: Random edge addition probability during augmentation, defaults to 0.1.
            patience: Early stopping patience in epochs, defaults to 50.
            inference_mode: ``'full'`` for CG linear response or ``'fast'`` for residual-force-only HyRES-F.
            cg_max_iter: Maximum conjugate gradient iterations, defaults to 20.
            cg_tol: Conjugate gradient residual tolerance, defaults to 1e-6.
            damping: HVP damping coefficient, defaults to 0.001.
            stiffness_beta: Structural stiffness coefficient, defaults to 0.01.
            node_features: Optional node feature matrix with shape ``(N, F)``; defaults to structural degree/strength features.
            allowed_nodes: Candidate node range for seed selection; defaults to None (all nodes).
            random_seed: Random seed for augmentation, initialization, and pretraining reproducibility.
            verbose: Whether to output training logs.
        """
        if gnn_variant not in ("GAT", "GCN", "SAGE", "Transformer", "GIN"):
            raise ValueError("gnn_variant must be one of 'GAT', 'GCN', 'SAGE', 'Transformer', 'GIN'")
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        if gnn_variant in ("GAT", "Transformer") and (
            hidden_dim < 8 or hidden_dim % 8 != 0
        ):
            raise ValueError("hidden_dim must be a positive multiple of 8 for GAT/Transformer")
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)) or weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if isinstance(neighbor_order, bool) or not isinstance(neighbor_order, int) or neighbor_order < 1:
            raise ValueError("neighbor_order must be a positive integer")
        for name, value in (
            ("alpha_min", alpha_min),
            ("alpha_max", alpha_max),
            ("alpha_beta", alpha_beta),
            ("h_target", h_target),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"{name} must be positive")
        if alpha_min > alpha_max:
            raise ValueError("alpha_min must not exceed alpha_max")
        if isinstance(alpha_gamma, bool) or not isinstance(alpha_gamma, (int, float)) or not 0 <= alpha_gamma <= 1:
            raise ValueError("alpha_gamma must be within [0, 1]")
        for name, value in (
            ("drop_edge_p", drop_edge_p),
            ("drop_feat_p", drop_feat_p),
            ("add_edge_p", add_edge_p),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
                raise ValueError(f"{name} must be within [0, 1)")
        if patience is not None and (
            isinstance(patience, bool) or not isinstance(patience, int) or patience < 1
        ):
            raise ValueError("patience must be a positive integer or None")
        if inference_mode not in ("full", "fast"):
            raise ValueError("inference_mode must be 'full' or 'fast'")
        if isinstance(cg_max_iter, bool) or not isinstance(cg_max_iter, int) or cg_max_iter < 1:
            raise ValueError("cg_max_iter must be a positive integer")
        if isinstance(cg_tol, bool) or not isinstance(cg_tol, (int, float)) or cg_tol <= 0:
            raise ValueError("cg_tol must be positive")
        if isinstance(damping, bool) or not isinstance(damping, (int, float)) or damping <= 0:
            raise ValueError("damping must be positive")
        if isinstance(stiffness_beta, bool) or not isinstance(stiffness_beta, (int, float)) or stiffness_beta <= 0:
            raise ValueError("stiffness_beta must be positive")
        if isinstance(random_seed, bool) or (
            random_seed is not None and (not isinstance(random_seed, int) or random_seed < 0)
        ):
            raise ValueError("random_seed must be a non-negative integer or None")

        self.gnn_variant = gnn_variant
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.neighbor_order = int(neighbor_order)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.alpha_beta = float(alpha_beta)
        self.h_target = float(h_target)
        self.alpha_gamma = float(alpha_gamma)
        self.drop_edge_p = float(drop_edge_p)
        self.drop_feat_p = float(drop_feat_p)
        self.add_edge_p = float(add_edge_p)
        self.patience = patience
        self.inference_mode = inference_mode
        self.cg_max_iter = int(cg_max_iter)
        self.cg_tol = float(cg_tol)
        self.damping = float(damping)
        self.stiffness_beta = float(stiffness_beta)
        self.random_seed = random_seed
        self.verbose = bool(verbose)
        self.weights_path = weights_path
        self.alpha = float(alpha_max)

        super().__init__(
            graph,
            pretrained=pretrained,
            weights_path=weights_path,
            device=device,
            diffusion_model="IC",
        )

        if node_features is not None and self.graph.num_nodes > 0:
            features = torch.as_tensor(node_features, dtype=torch.float32, device=self.device)
            if features.dim() != 2 or features.shape[0] != self.graph.num_nodes or features.shape[1] == 0:
                raise ValueError(
                    f"node_features must have shape ({self.graph.num_nodes}, F) with F > 0, "
                    f"got {tuple(features.shape)}"
                )
            if not torch.isfinite(features).all():
                raise ValueError("node_features must contain only finite values")
            self._explicit_features = features
        else:
            self._explicit_features = None

        self.allowed_nodes: Optional[List[int]] = None
        if allowed_nodes is not None:
            allowed = sorted({int(node) for node in allowed_nodes})
            for node in allowed:
                if node < 0 or node >= self.graph.num_nodes:
                    raise ValueError(f"allowed_nodes contains out-of-range node: {node}")
            if not allowed and self.graph.num_nodes > 0:
                raise ValueError("allowed_nodes must not be empty")
            self.allowed_nodes = allowed

        if pretrained and weights_path is None:
            raise FileNotFoundError(
                "HyRESAlgorithm has no built-in pretrained weights; please provide weights_path, "
                "or set pretrained=False to use train()/run() for automatic training."
            )
        if weights_path is not None:
            self._load_weights(weights_path)

    def _build_default_features(self) -> torch.Tensor:
        num_nodes = self.graph.num_nodes
        features = np.zeros((num_nodes, 4), dtype=np.float64)
        for node in range(num_nodes):
            out_degree = float(self.graph.out_degree(node))
            in_degree = float(self.graph.in_degree(node)) if self.graph.directed else out_degree
            out_strength = 0.0
            in_strength = 0.0
            for _, weight in self.graph.out_neighbors_with_weights(node):
                out_strength += float(weight)
            if self.graph.directed:
                for neighbor in self.graph.in_neighbors(node):
                    in_strength += float(self.graph.get_edge_weight(neighbor, node))
            else:
                in_strength = out_strength
            features[node] = [out_degree, in_degree, out_strength, in_strength]
        features = np.log1p(features)
        mean = features.mean(axis=0)
        std = features.std(axis=0)
        normalized = np.divide(
            features - mean,
            std + 1e-9,
            out=np.zeros_like(features),
            where=np.ones_like(features, dtype=bool),
        )
        ones = np.ones((num_nodes, 1), dtype=np.float64)
        combined = np.concatenate([normalized, ones], axis=1)
        return torch.tensor(combined, dtype=torch.float32, device=self.device)

    def _get_node_features(self) -> torch.Tensor:
        if self._explicit_features is not None:
            return self._explicit_features.to(self.device)
        return self._build_default_features()

    def _build_edge_index(self) -> torch.Tensor:
        edges = sorted(self.graph.edges.keys())
        if not edges:
            return torch.empty((2, 0), dtype=torch.long, device=self.device)
        return torch.tensor(edges, dtype=torch.long, device=self.device).t().contiguous()

    def _create_model(self, input_dim: int, hidden_dim: int, gnn_variant: str, num_layers: int) -> GraphEncoder:
        return GraphEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            gnn_variant=gnn_variant,
            num_layers=num_layers,
        ).to(self.device)

    def _load_weights(self, weights_path: Optional[str] = None):
        """Load pretrained HyRES encoder weights.

        Args:
            weights_path: Path to the pretrained weights file.

        Raises:
            FileNotFoundError: Raised when the weights file does not exist.
            ValueError: Raised when the weights file is invalid or incompatible with the graph.
        """
        if weights_path is None:
            raise FileNotFoundError("weights_path must be provided")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights file does not exist: {weights_path}")
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
            raise ValueError("Invalid HyRES weights file: missing state_dict")
        config = checkpoint.get("config", {})
        if not isinstance(config, dict):
            raise ValueError("Invalid HyRES weights file: invalid config")
        input_dim = int(config.get("input_dim", 0))
        if input_dim <= 0:
            raise ValueError("Invalid HyRES weights file: missing input_dim")
        features = self._get_node_features()
        if features.shape[1] != input_dim:
            raise ValueError(
                f"Feature dimension mismatch: weights expect {input_dim}, current features have {features.shape[1]}"
            )
        hidden_dim = int(config.get("hidden_dim", self.hidden_dim))
        gnn_variant = str(config.get("gnn_variant", self.gnn_variant))
        num_layers = int(config.get("num_layers", self.num_layers))
        model = self._create_model(input_dim, hidden_dim, gnn_variant, num_layers)
        try:
            model.load_state_dict(checkpoint["state_dict"])
        except RuntimeError as exc:
            raise ValueError(f"Invalid HyRES weights file: {exc}") from exc
        model.eval()
        self.model = model
        self.hidden_dim = hidden_dim
        self.gnn_variant = gnn_variant
        self.num_layers = num_layers
        self.alpha = float(config.get("alpha", self.alpha))

    def save(self, path: str):
        """Save the current HyRES encoder and configuration.

        Args:
            path: Output weights path.

        Raises:
            RuntimeError: Raised when the HyRES model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError("The HyRES model has not been trained yet; cannot save weights")
        checkpoint = {
            "state_dict": self.model.state_dict(),
            "config": {
                "input_dim": int(self.model.input_dim),
                "hidden_dim": int(self.model.hidden_dim),
                "gnn_variant": self.model.gnn_variant,
                "num_layers": int(self.model.num_layers),
                "alpha": float(self.alpha),
            },
        }
        torch.save(checkpoint, path)

    def _augment(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        augmented_features = features.clone()
        augmented_edges = edge_index.clone()
        if edge_index.shape[1] > 0:
            if self.drop_edge_p > 0:
                augmented_edges, _ = dropout_edge(augmented_edges, p=self.drop_edge_p)
            if self.add_edge_p > 0:
                augmented_edges, _ = add_random_edge(
                    augmented_edges,
                    p=self.add_edge_p,
                    num_nodes=features.shape[0],
                )
            augmented_edges = augmented_edges.long()
        if self.drop_feat_p > 0:
            drop_mask = torch.rand(features.shape[1], device=features.device) < self.drop_feat_p
            augmented_features[:, drop_mask] = 0.0
        return augmented_features, augmented_edges

    def _train_impl(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        save_path: Optional[str],
        verbose: bool,
    ) -> "HyRESAlgorithm":
        num_nodes = self.graph.num_nodes
        model = self._create_model(
            input_dim=features.shape[1],
            hidden_dim=self.hidden_dim,
            gnn_variant=self.gnn_variant,
            num_layers=self.num_layers,
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        alpha = self.alpha_max
        best_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        patience_counter = 0
        loss_value = 0.0

        for epoch in range(self.epochs):
            model.train()
            augmented_features, augmented_edges = self._augment(features, edge_index)
            embeddings, _ = model(augmented_features, augmented_edges)
            z = _l2_normalize(embeddings)
            loss, components = _align_unif_loss(
                z,
                augmented_edges,
                alpha=alpha,
                neighbor_order=self.neighbor_order,
            )
            hp = -math.log(components["unif"] + 1e-6)
            alpha_pred = _compute_alpha_t(
                self.alpha_min,
                self.alpha_max,
                self.alpha_beta,
                self.h_target,
                hp,
            )
            alpha = (1.0 - self.alpha_gamma) * alpha + self.alpha_gamma * alpha_pred
            loss_value = float(loss.detach().cpu())

            if loss_value < best_loss:
                best_loss = loss_value
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if verbose and (epoch == 0 or epoch == self.epochs - 1 or (epoch + 1) % 10 == 0):
                print(
                    f"[HyRES] epoch {epoch + 1}/{self.epochs}, "
                    f"loss={components['loss']:.6f}, align={components['align']:.6f}, "
                    f"unif={components['unif']:.6f}, alpha={alpha:.6f}"
                )
            if self.patience is not None and patience_counter >= self.patience:
                if verbose:
                    print(f"[HyRES] early stopping at epoch {epoch + 1}, best loss={best_loss:.6f}")
                break

        model.load_state_dict(best_state)
        model.eval()
        self.model = model
        self.alpha = alpha
        if save_path is not None:
            self.save(save_path)
        if verbose:
            print(f"[HyRES] training finished, best loss={best_loss:.6f}")
        return self

    def train(self, save_path: Optional[str] = None, verbose: Optional[bool] = None) -> "HyRESAlgorithm":
        """Pretrain the HyRES GNN encoder with alignment/uniformity energy.

        Args:
            save_path: Optional weights save path.
            verbose: Whether to output training logs; defaults to ``verbose`` from initialization.

        Returns:
            HyRESAlgorithm: Returns self for method chaining.

        Raises:
            ValueError: Raised when the graph is empty.
        """
        if self.graph.num_nodes == 0:
            raise ValueError("Cannot train the HyRES model on an empty graph")
        if verbose is None:
            verbose = self.verbose
        features = self._get_node_features()
        edge_index = self._build_edge_index()

        if self.random_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.random_seed)
                np_state = np.random.get_state()
                py_state = random.getstate()
                random.seed(self.random_seed)
                np.random.seed(self.random_seed)
                try:
                    return self._train_impl(features, edge_index, save_path, verbose)
                finally:
                    np.random.set_state(np_state)
                    random.setstate(py_state)
        return self._train_impl(features, edge_index, save_path, verbose)

    def _ensure_model(self):
        if self.model is not None:
            return
        if self.weights_path is not None:
            self._load_weights(self.weights_path)
        else:
            self.train()

    def _compute_influence_scores(self) -> Tuple[torch.Tensor, List[Dict[int, float]]]:
        features = self._get_node_features()
        edge_index = self._build_edge_index()
        with torch.no_grad():
            embeddings, _ = self.model(features, edge_index)
            z = F.normalize(embeddings, p=2, dim=1)
        analyzer = InfluenceAnalyzer(z, edge_index, alpha=self.alpha)

        num_nodes = self.graph.num_nodes
        node_scores = torch.zeros(num_nodes, dtype=torch.float32)
        edge_scores: List[Dict[int, float]] = [{} for _ in range(num_nodes)]
        neighbor_map: List[Set[int]] = [set() for _ in range(num_nodes)]
        if edge_index.shape[1] > 0:
            row, col = edge_index
            for src, dst in zip(row.tolist(), col.tolist()):
                neighbor_map[int(src)].add(int(dst))
                neighbor_map[int(dst)].add(int(src))

        for node in range(num_nodes):
            if self.inference_mode == "full":
                delta_z = analyzer.solve_influence(
                    node,
                    max_iter=self.cg_max_iter,
                    tol=self.cg_tol,
                    damping=self.damping,
                    beta=self.stiffness_beta,
                )
            else:
                with torch.enable_grad():
                    delta_z = analyzer._compute_residual_force_fast(node)
            influence = delta_z.norm(dim=1).detach().cpu()
            influence[node] = 0.0
            node_scores[node] = influence.sum()
            edge_scores[node] = {
                int(neighbor): float(influence[neighbor]) for neighbor in neighbor_map[node]
            }
        return node_scores, edge_scores

    def _greedy_select(
        self,
        node_scores: torch.Tensor,
        edge_scores: Sequence[Dict[int, float]],
        k: int,
        allowed: List[int],
    ) -> List[int]:
        num_nodes = self.graph.num_nodes
        sorted_nodes = sorted(allowed, key=lambda node: (-float(node_scores[node]), node))
        top_scores: Dict[int, float] = {}
        selected: Set[int] = set()
        seeds: List[int] = []
        max_candidates = min(math.ceil(1.5 * k), len(sorted_nodes))

        while len(seeds) < k:
            best_node: Optional[int] = None
            best_gain = 0.0
            tried = 0
            for node in sorted_nodes:
                if node in selected:
                    continue
                gain_sum = 0.0
                for neighbor, value in edge_scores[node].items():
                    diff = value - top_scores.get(neighbor, 0.0)
                    if diff >= 0:
                        gain_sum += diff
                if gain_sum > best_gain:
                    best_gain = gain_sum
                    best_node = node
                tried += 1
                if tried >= max_candidates:
                    break
            if best_node is None:
                best_node = next(node for node in sorted_nodes if node not in selected)
            seeds.append(best_node)
            selected.add(best_node)
            for neighbor, value in edge_scores[best_node].items():
                if value > top_scores.get(neighbor, 0.0):
                    top_scores[neighbor] = value
            if len(seeds) == num_nodes:
                break
        return seeds

    def _select_seeds(self, k: int) -> List[int]:
        allowed = list(range(self.graph.num_nodes)) if self.allowed_nodes is None else self.allowed_nodes
        if len(allowed) < k:
            raise ValueError(
                f"Number of available candidate nodes ({len(allowed)}) is less than budget k ({k})"
            )
        if len(allowed) == k:
            return sorted(allowed)
        node_scores, edge_scores = self._compute_influence_scores()
        return self._greedy_select(node_scores, edge_scores, k, allowed)

    def run(self, k: int) -> Set[int]:
        """Run HyRES to select k seed nodes.

        Args:
            k: Number of seed nodes to select.

        Returns:
            Set[int]: Set of selected seed nodes.

        Raises:
            TypeError: Raised when ``k`` is not an integer.
            ValueError: Raised when there are fewer allowed candidate nodes than ``k``.
        """
        num_nodes = self.graph.num_nodes
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if num_nodes == 0 or k <= 0:
            self.seeds = []
            return set()
        if self.allowed_nodes is not None:
            if len(self.allowed_nodes) < k:
                raise ValueError(
                    f"Number of available candidate nodes ({len(self.allowed_nodes)}) is less than budget k ({k})"
                )
            if len(self.allowed_nodes) == k:
                self.seeds = list(self.allowed_nodes)
                return set(self.seeds)
        if k >= num_nodes:
            self.seeds = list(range(num_nodes))
            return set(self.seeds)

        self._ensure_model()
        selected = self._select_seeds(k)
        self.seeds = [int(node) for node in selected]
        return set(self.seeds)
