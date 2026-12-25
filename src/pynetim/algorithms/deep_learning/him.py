"""HIM influence maximization algorithm."""

from __future__ import annotations

import heapq
import os
import random
from typing import Iterable, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_dl import BaseDLAlgorithm

if TYPE_CHECKING:
    from ...graph import IMGraph


def _lorentzian_vector(x: torch.Tensor, curvature: torch.Tensor) -> torch.Tensor:
    """Map Euclidean tangent vectors onto the Lorentz hyperboloid."""
    x0 = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + curvature)
    return torch.cat((x0, x), dim=-1)


def _lorentz_inner(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute Lorentzian inner product for vectors in Minkowski space."""
    xy = x * y
    xy = torch.cat((-xy[..., :1], xy[..., 1:]), dim=-1)
    return torch.sum(xy, dim=-1)


def _squared_lorentzian_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    curvature: torch.Tensor,
) -> torch.Tensor:
    """Compute squared Lorentzian distance between hyperboloid points."""
    return -2.0 * curvature - 2.0 * _lorentz_inner(x, y)


def _givens_rotations(rotations: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply block-wise 2D Givens rotations to the last dimension."""
    givens = rotations.view(rotations.shape[0], -1, 2)
    givens = givens / torch.norm(givens, p=2, dim=-1, keepdim=True).clamp_min(1e-15)
    x_pair = x.view(x.shape[0], -1, 2)
    x_rot = givens[:, :, 0:1] * x_pair + givens[:, :, 1:] * torch.cat(
        (-x_pair[:, :, 1:], x_pair[:, :, 0:1]), dim=-1
    )
    return x_rot.view(x.shape)


class HIM(nn.Module):
    """Hyperbolic influence representation model for HIM.

    Learns node embeddings in Lorentz hyperbolic space from social edges and
    sampled influence propagation paths. Highly influential nodes move closer
    to the origin of the hyperboloid.
    """

    def __init__(
        self,
        num_nodes: int,
        degrees: Sequence[float],
        dim: int = 32,
        init_size: float = 0.1,
        num_negs: int = 10,
        curvature: float = 1.0,
        directed: bool = False,
        in_degrees: Optional[Sequence[float]] = None,
        device: str = "cpu",
    ):
        """Initialize the HIM model.

        Args:
            num_nodes: Number of nodes in the graph.
            degrees: Node out-degree (or undirected degree) sequence.
            dim: Embedding dimension; must be an even positive integer.
            init_size: Scale of degree-aware random embedding initialization.
            num_negs: Number of negative samples per positive edge.
            curvature: Positive curvature of the Lorentz hyperboloid.
            directed: Whether the graph is directed.
            in_degrees: Node in-degree sequence for directed graphs.
            device: Compute device.
        """
        super().__init__()
        if num_nodes <= 0:
            raise ValueError("num_nodes must be a positive integer")
        if dim <= 0 or dim % 2 != 0:
            raise ValueError("dim must be an even positive integer")
        if init_size <= 0:
            raise ValueError("init_size must be positive")
        if num_negs <= 0:
            raise ValueError("num_negs must be a positive integer")
        if curvature <= 0:
            raise ValueError("curvature must be positive")
        if len(degrees) != num_nodes:
            raise ValueError("degrees length must match num_nodes")
        if directed and (in_degrees is None or len(in_degrees) != num_nodes):
            raise ValueError("in_degrees length must match num_nodes for directed graphs")

        self.device = torch.device(device)
        self.n_nodes = int(num_nodes)
        self.n_dim = int(dim)
        self.init_size = float(init_size)
        self.num_negs = int(num_negs)
        self.directed = bool(directed)

        degree_tensor = torch.tensor(list(degrees), dtype=torch.float32, device=self.device)
        self.register_buffer("degrees", degree_tensor)
        if directed:
            in_degree_tensor = torch.tensor(
                list(in_degrees), dtype=torch.float32, device=self.device
            )
            self.register_buffer("in_degrees", in_degree_tensor)
        else:
            self.register_buffer("in_degrees", degree_tensor.clone())
        self.register_buffer("max_degree", self.degrees.max().clamp_min(1.0))
        self.register_buffer("c", torch.tensor(float(curvature), device=self.device))

        self.embs = nn.Embedding(self.n_nodes, self.n_dim).to(self.device)
        self._init_embeddings()
        self.bias_fr = nn.Embedding(self.n_nodes, 1).to(self.device)
        self.bias_fr.weight.data.zero_()
        self.bias_to = nn.Embedding(self.n_nodes, 1).to(self.device)
        self.bias_to.weight.data.zero_()

        self.social_rot = nn.Embedding(2, self.n_dim).to(self.device)
        self.social_rot.weight.data[:, ::2] = 1.0
        self.social_rot.weight.data[:, 1::2] = 0.0
        self.diffusion_rot = nn.Embedding(2, self.n_dim).to(self.device)
        self.diffusion_rot.weight.data[:, ::2] = 1.0
        self.diffusion_rot.weight.data[:, 1::2] = 0.0

    def _init_embeddings(self):
        init_degree_emb = self.degrees.unsqueeze(1).expand(self.n_nodes, self.n_dim) + 1.0
        noise = torch.randn(init_degree_emb.size(), device=self.device)
        self.embs.weight.data = (1.0 / init_degree_emb) * noise * self.init_size

    def _get_embs(
        self,
        node_idx: torch.Tensor,
        rot_type: str,
        direct: int,
    ) -> torch.Tensor:
        embs = self.embs(node_idx)
        if rot_type == "social":
            rot_embedding = self.social_rot
        elif rot_type == "diffusion":
            rot_embedding = self.diffusion_rot
        else:
            raise ValueError("rot_type must be 'social' or 'diffusion'")
        rot_idx = torch.full_like(node_idx, direct)
        rot_mat = rot_embedding(rot_idx)
        return _givens_rotations(
            rot_mat.view(-1, self.n_dim), embs.view(-1, self.n_dim)
        ).view(embs.size())

    def _similarity_score(
        self,
        context_vecs: torch.Tensor,
        target_vecs: torch.Tensor,
    ) -> torch.Tensor:
        x0 = torch.sqrt(torch.sum(context_vecs * context_vecs, dim=-1, keepdim=True) + self.c)
        y0 = -torch.sqrt(torch.sum(target_vecs * target_vecs, dim=-1, keepdim=True) + self.c)
        u = torch.cat((context_vecs, x0), dim=-1)
        v = torch.cat((target_vecs, y0), dim=-1)
        inner = torch.bmm(u, v.transpose(1, 2))
        return 2.0 * self.c + 2.0 * inner

    def _score(
        self,
        sources: torch.Tensor,
        targets: torch.Tensor,
        rot_type: str,
    ) -> torch.Tensor:
        context_vecs = self._get_embs(sources, rot_type=rot_type, direct=0)
        target_vecs = self._get_embs(targets, rot_type=rot_type, direct=1)
        dist_score = self._similarity_score(context_vecs, target_vecs)
        bias_fr = self.bias_fr(sources)
        bias_to = self.bias_to(targets).permute(0, 2, 1)
        return dist_score + bias_fr + bias_to

    def _get_neg_samples(self, data: torch.Tensor) -> torch.Tensor:
        return torch.randint(self.n_nodes, (data.shape[0], self.num_negs), device=self.device)

    def _positive_weight(self, targets: torch.Tensor) -> torch.Tensor:
        if self.directed:
            degrees = self.in_degrees[targets] + 1.0
        else:
            degrees = self.degrees[targets]
        return degrees.unsqueeze(1).clamp_min(1.0)

    def forward(self, edges: torch.Tensor) -> torch.Tensor:
        """Compute social-link loss for a batch of directed edge pairs.

        Args:
            edges: Long tensor of shape ``(B, 2)`` with source and target node ids.

        Returns:
            torch.Tensor: Scalar social edge loss.
        """
        sources = edges[:, 0:1]
        targets = edges[:, 1:2]
        neg_targets = self._get_neg_samples(targets)
        positive_score = self._score(sources, targets, rot_type="social")
        positive_score = positive_score / self._positive_weight(targets)
        negative_score = self._score(sources, neg_targets, rot_type="social")
        positive_loss = F.logsigmoid(positive_score).sum()
        negative_loss = F.logsigmoid(-negative_score).sum()
        return -(positive_loss + negative_loss)

    def _activate_adjustment(self, sources: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        active_embs = self.embs(sources)
        source_weights = self.degrees[sources] / self.max_degree
        active_vecs = _lorentzian_vector(active_embs, self.c)
        origin = torch.zeros_like(active_vecs)
        origin[..., 0] = torch.sqrt(self.c)
        score = _squared_lorentzian_distance(active_vecs, origin, self.c)
        score = score * source_weights
        sum_loss = score.sum()
        loss = F.logsigmoid(-score).sum()
        return loss, sum_loss

    def train_dynamic_embeds(self, edges: torch.Tensor) -> torch.Tensor:
        """Compute diffusion-path loss with active-degree adjustment.

        Args:
            edges: Long tensor of shape ``(B, 2)`` with propagation source and target ids.

        Returns:
            torch.Tensor: Scalar diffusion loss.
        """
        sources = edges[:, 0:1]
        targets = edges[:, 1:2]
        neg_targets = self._get_neg_samples(targets)
        positive_score = self._score(sources, targets, rot_type="diffusion")
        positive_score = positive_score / self._positive_weight(targets)
        negative_score = self._score(sources, neg_targets, rot_type="diffusion")
        positive_loss = F.logsigmoid(positive_score).sum()
        negative_loss = F.logsigmoid(-negative_score).sum()
        edge_loss = -(positive_loss + negative_loss)
        _, active_sum_loss = self._activate_adjustment(sources)
        return edge_loss + active_sum_loss

    def get_node_embeddings(self) -> torch.Tensor:
        """Return the current Euclidean embedding parameters."""
        return self.embs.weight.detach()


class _AdaptiveCandidateHeap:
    """Min-heap with duplicate updates handled through version entries."""

    def __init__(self):
        self._heap: List[Tuple[float, int, int]] = []
        self._values = {}
        self._versions = {}
        self._counter = 0

    def add_or_update(self, node: int, value: float):
        self._counter += 1
        self._versions[node] = self._counter
        self._values[node] = value
        heapq.heappush(self._heap, (value, node, self._counter))

    def remove(self, node: int):
        self._versions.pop(node, None)
        self._values.pop(node, None)

    def __contains__(self, node: int) -> bool:
        return node in self._values

    def values(self):
        return self._values

    def pop_min(self) -> Tuple[Optional[int], Optional[float]]:
        while self._heap:
            value, node, version = heapq.heappop(self._heap)
            if self._versions.get(node) == version:
                self._versions.pop(node, None)
                self._values.pop(node, None)
                return node, value
        return None, None


def _select_him_embeddings(
    graph: "IMGraph",
    embeddings: torch.Tensor,
    k: int,
    allowed_nodes: Sequence[int],
    method: str,
    window_size: int,
    curvature: float,
) -> List[int]:
    """Select seeds from HIM hyperbolic embeddings.

    Args:
        graph: Input graph.
        embeddings: Euclidean tangent embeddings of shape ``(N, dim)``.
        k: Number of seeds to select.
        allowed_nodes: Sorted candidate node ids.
        method: ``'ASW'`` for adaptive sliding window or ``'HBO'`` for top-k hyperbolic origin distance.
        window_size: Candidate window size for ASW.
        curvature: Lorentz curvature.

    Returns:
        List[int]: Selected seed nodes in selection order.
    """
    allowed = list(allowed_nodes)
    if k >= len(allowed):
        return allowed[:k]

    device = embeddings.device
    curvature_tensor = torch.tensor(float(curvature), dtype=embeddings.dtype, device=device)
    lorentz = _lorentzian_vector(embeddings, curvature_tensor)
    origin = torch.zeros_like(lorentz)
    origin[:, 0] = torch.sqrt(curvature_tensor)
    hbo = _squared_lorentzian_distance(lorentz, origin, curvature_tensor).detach().cpu()

    sorted_nodes = sorted(allowed, key=lambda node: (float(hbo[node]), node))
    if method == "HBO":
        return sorted_nodes[:k]

    window = max(1, min(window_size, len(sorted_nodes) - 1))
    candidates = _AdaptiveCandidateHeap()
    for node in sorted_nodes[1:1 + window]:
        candidates.add_or_update(node, float(hbo[node]))
    window_position = 1 + window

    seeds: List[int] = []
    selected: Set[int] = set()
    current = sorted_nodes[0]

    for step in range(k):
        if current is None or current in selected:
            current, _ = candidates.pop_min()
            if current is None:
                current = next(node for node in sorted_nodes if node not in selected)
        seeds.append(current)
        selected.add(current)
        candidates.remove(current)

        neighbors = [
            node for node in graph.out_neighbors(current)
            if node in candidates and node not in selected
        ]
        if neighbors:
            current_hbo = float(hbo[current])
            degree = graph.out_degree(current)
            degree_weight = 1.0 / degree if degree > 0 else 0.0
            neighbor_tensor = torch.tensor(neighbors, dtype=torch.long, device=device)
            current_vec = lorentz[current].unsqueeze(0)
            neighbor_vecs = lorentz[neighbor_tensor]
            distances = _squared_lorentzian_distance(
                current_vec.expand_as(neighbor_vecs), neighbor_vecs, curvature_tensor
            ).detach()
            weights = torch.softmax(1.0 / distances.clamp_min(1e-12), dim=-1).cpu().tolist()
            values = candidates.values()
            for node, weight in zip(neighbors, weights):
                candidates.add_or_update(
                    node, values[node] + current_hbo * degree_weight * weight
                )

        next_node, _ = candidates.pop_min()
        if window_position < len(sorted_nodes):
            candidate = sorted_nodes[window_position]
            window_position += 1
            while candidate in selected or candidate in candidates:
                if window_position >= len(sorted_nodes):
                    candidate = None
                    break
                candidate = sorted_nodes[window_position]
                window_position += 1
            if candidate is not None:
                candidates.add_or_update(candidate, float(hbo[candidate]))
        if next_node is None:
            next_node, _ = candidates.pop_min()
        if next_node is None and step + 1 < k:
            for node in sorted_nodes:
                if node not in selected:
                    next_node = node
                    break
        current = next_node

    return seeds


class HIMAlgorithm(BaseDLAlgorithm):
    """HIM: hyperbolic influence representation learning for influence maximization.

    HIM learns node embeddings in Lorentz hyperbolic space from the social graph
    and sampled influence propagation paths. Highly influential nodes are pulled
    toward the hyperbolic origin. Seeds are selected by adaptive sliding-window
    hyperbolic scoring (``'ASW'``, the default HIM method) or by top-k origin
    distance (``'HBO'``, corresponding to the HIM_MD variant).

    Diffusion paths are sampled with PyNetIM's own IC/LT logic; the algorithm
    does not depend on ``ndlib``.

    Attributes:
        model: Trained :class:`HIM` model.
        seeds: List of seeds selected by the last run.
        device: Compute device.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import HIMAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = HIMAlgorithm(graph, diffusion_model='IC', random_seed=42)
        >>> seeds = algo.run(k=10)

    References:
        Qiao, H., Feng, S., Zhou, M., Li, X., Ye, Y., Li, F., Shang, S., & Ong, Y.-S.
        (2026). Influence Strength Estimation in Hyperbolic Space for Social
        Influence Maximization. IEEE Transactions on Knowledge and Data
        Engineering. DOI: 10.1109/TKDE.2026.3683562.
        arXiv:2502.13571. https://github.com/PlaymakerQ/HIM
    """

    def __init__(
        self,
        graph: "IMGraph",
        diffusion_model: str = "IC",
        device: str = "auto",
        pretrained: bool = False,
        weights_path: Optional[str] = None,
        dim: int = 32,
        init_size: float = 0.1,
        num_negs: int = 10,
        epochs: int = 50,
        batch_size: int = 64,
        learning_rate: float = 0.01,
        num_instances: int = 10,
        train_seed_size: Optional[int] = None,
        seed_pool_ratio: float = 0.2,
        seed_sample_mode: str = "degree",
        selection_method: str = "ASW",
        window_size: int = 10,
        curvature: float = 1.0,
        allowed_nodes: Optional[Iterable[int]] = None,
        random_seed: Optional[int] = None,
        verbose: bool = False,
    ):
        """Initialize the HIM algorithm.

        Args:
            graph: Input graph object.
            diffusion_model: Diffusion model used for propagation sampling, supports ``'IC'`` or ``'LT'``.
            device: Compute device, supports ``'auto'``, ``'cpu'``, ``'cuda'``.
            pretrained: Whether to load pretrained weights; ``weights_path`` must be provided when enabled.
            weights_path: Path to the pretrained weights file.
            dim: Embedding dimension; must be an even positive integer, defaults to 32.
            init_size: Scale of degree-aware embedding initialization, defaults to 0.1.
            num_negs: Number of negative samples per edge, defaults to 10.
            epochs: Number of training epochs, defaults to 50.
            batch_size: Training batch size, defaults to 64.
            learning_rate: Adam learning rate, defaults to 0.01.
            num_instances: Number of sampled propagation cascades per training, defaults to 10.
            train_seed_size: Number of seeds used for cascade sampling; defaults to ``k`` from ``run()``.
            seed_pool_ratio: Top-degree candidate pool ratio for degree-based seed sampling, defaults to 0.2.
            seed_sample_mode: Cascade seed sampling mode, supports ``'degree'`` or ``'random'``, defaults to ``'degree'``.
            selection_method: Seed selection method, supports ``'ASW'`` (HIM) or ``'HBO'`` (HIM_MD), defaults to ``'ASW'``.
            window_size: Sliding window size for ASW, defaults to 10.
            curvature: Positive Lorentz curvature, defaults to 1.0.
            allowed_nodes: Candidate node range for seed selection; defaults to None (all nodes).
            random_seed: Random seed for cascade sampling, model initialization, and training reproducibility.
            verbose: Whether to output training logs.
        """
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 or dim % 2 != 0:
            raise ValueError("dim must be an even positive integer")
        if isinstance(num_negs, bool) or not isinstance(num_negs, int) or num_negs < 1:
            raise ValueError("num_negs must be a positive integer")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(num_instances, bool) or not isinstance(num_instances, int) or num_instances < 1:
            raise ValueError("num_instances must be a positive integer")
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ValueError("window_size must be a positive integer")
        if isinstance(init_size, bool) or not isinstance(init_size, (int, float)) or init_size <= 0:
            raise ValueError("init_size must be positive")
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if isinstance(curvature, bool) or not isinstance(curvature, (int, float)) or curvature <= 0:
            raise ValueError("curvature must be positive")
        if isinstance(seed_pool_ratio, bool) or not isinstance(seed_pool_ratio, (int, float)) or not 0 < seed_pool_ratio <= 1:
            raise ValueError("seed_pool_ratio must be within (0, 1]")
        if seed_sample_mode not in ("degree", "random"):
            raise ValueError("seed_sample_mode must be 'degree' or 'random'")
        selection_method = selection_method.upper()
        if selection_method not in ("ASW", "HBO"):
            raise ValueError("selection_method must be 'ASW' or 'HBO'")
        if train_seed_size is not None and (
            isinstance(train_seed_size, bool)
            or not isinstance(train_seed_size, int)
            or train_seed_size < 1
        ):
            raise ValueError("train_seed_size must be a positive integer or None")
        if isinstance(random_seed, bool) or (
            random_seed is not None and (not isinstance(random_seed, int) or random_seed < 0)
        ):
            raise ValueError("random_seed must be a non-negative integer or None")

        self.dim = int(dim)
        self.init_size = float(init_size)
        self.num_negs = int(num_negs)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.num_instances = int(num_instances)
        self.train_seed_size = train_seed_size
        self.seed_pool_ratio = float(seed_pool_ratio)
        self.seed_sample_mode = seed_sample_mode
        self.selection_method = selection_method
        self.window_size = int(window_size)
        self.curvature = float(curvature)
        self.random_seed = random_seed
        self.verbose = bool(verbose)
        self.weights_path = weights_path

        super().__init__(
            graph,
            pretrained=pretrained,
            weights_path=weights_path,
            device=device,
            diffusion_model=diffusion_model,
        )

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
                "HIMAlgorithm has no built-in pretrained weights; please provide weights_path, "
                "or set pretrained=False to use train()/run() for automatic training."
            )
        if weights_path is not None:
            self._load_weights(weights_path)

    def _degrees(self) -> List[float]:
        return [float(self.graph.out_degree(node)) for node in range(self.graph.num_nodes)]

    def _in_degrees(self) -> Optional[List[float]]:
        if not self.graph.directed:
            return None
        return [float(self.graph.in_degree(node)) for node in range(self.graph.num_nodes)]

    def _create_model(self, dim: int) -> HIM:
        return HIM(
            num_nodes=self.graph.num_nodes,
            degrees=self._degrees(),
            dim=dim,
            init_size=self.init_size,
            num_negs=self.num_negs,
            curvature=self.curvature,
            directed=self.graph.directed,
            in_degrees=self._in_degrees(),
            device=str(self.device),
        ).to(self.device)

    def _load_weights(self, weights_path: Optional[str] = None):
        """Load pretrained HIM model weights.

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
        state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
        if not isinstance(state_dict, dict) or "embs.weight" not in state_dict:
            raise ValueError("Invalid HIM weights file: missing embs.weight")
        node_embedding = state_dict["embs.weight"]
        if node_embedding.dim() != 2 or node_embedding.shape[0] != self.graph.num_nodes:
            raise ValueError(
                f"Number of nodes in weights does not match the current graph: weights have "
                f"{node_embedding.shape[0]}, current graph has {self.graph.num_nodes}"
            )
        dim = int(node_embedding.shape[1])
        if dim <= 0 or dim % 2 != 0:
            raise ValueError("Invalid HIM weights: embedding dimension must be an even positive integer")
        if "c" in state_dict:
            self.curvature = float(state_dict["c"].reshape(-1)[0].item())
        model = self._create_model(dim)
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as exc:
            raise ValueError(f"Invalid HIM weights file: {exc}") from exc
        model.eval()
        self.model = model
        self.dim = dim

    def save(self, path: str):
        """Save the current HIM model weights.

        Args:
            path: Output weights path.

        Raises:
            RuntimeError: Raised when the HIM model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError("The HIM model has not been trained yet; cannot save weights")
        torch.save(self.model.state_dict(), path)

    def _sample_cascades(self, num_seeds: int) -> List[torch.Tensor]:
        """Sample propagation cascades with PyNetIM's IC/LT dynamics."""
        num_nodes = self.graph.num_nodes
        rng = random.Random(self.random_seed)
        degrees = self._degrees()
        sorted_by_degree = sorted(range(num_nodes), key=lambda node: (-degrees[node], node))
        pool_size = max(1, min(num_nodes, int(round(num_nodes * self.seed_pool_ratio))))
        degree_pool = sorted_by_degree[:pool_size]

        def sample_seeds() -> List[int]:
            if self.seed_sample_mode == "degree":
                pool = degree_pool
                count = min(num_seeds, len(pool))
            else:
                pool = list(range(num_nodes))
                count = min(num_seeds, num_nodes)
            return rng.sample(pool, count)

        cascades: List[torch.Tensor] = []
        for _ in range(self.num_instances):
            seeds = sample_seeds()
            if self.diffusion_model.__name__ == "IndependentCascadeModel":
                edges = self._simulate_ic_cascade(seeds, rng)
            else:
                edges = self._simulate_lt_cascade(seeds, rng)
            if edges:
                cascades.append(
                    torch.tensor(edges, dtype=torch.long, device=self.device)
                )
        return cascades

    def _simulate_ic_cascade(
        self,
        seeds: List[int],
        rng: random.Random,
    ) -> List[Tuple[int, int]]:
        active = set(seeds)
        frontier = list(seeds)
        edges: List[Tuple[int, int]] = []
        while frontier:
            next_frontier: List[int] = []
            for source in frontier:
                for target in self.graph.out_neighbors(source):
                    if target in active:
                        continue
                    weight = float(self.graph.get_edge_weight(source, target))
                    if rng.random() < weight:
                        active.add(target)
                        next_frontier.append(target)
                        edges.append((int(source), int(target)))
            frontier = next_frontier
        return edges

    def _simulate_lt_cascade(
        self,
        seeds: List[int],
        rng: random.Random,
    ) -> List[Tuple[int, int]]:
        thresholds = [rng.random() for _ in range(self.graph.num_nodes)]
        active = set(seeds)
        edges: List[Tuple[int, int]] = []
        while True:
            newly_active: List[Tuple[int, int]] = []
            for node in range(self.graph.num_nodes):
                if node in active:
                    continue
                weights: List[Tuple[int, float]] = []
                for neighbor in self.graph.in_neighbors(node):
                    if neighbor in active:
                        weight = float(self.graph.get_edge_weight(neighbor, node))
                        if weight > 0:
                            weights.append((int(neighbor), weight))
                total = sum(weight for _, weight in weights)
                if total <= 0 or total < thresholds[node]:
                    continue
                draw = rng.random() * total
                cumulative = 0.0
                parent = weights[-1][0]
                for neighbor, weight in weights:
                    cumulative += weight
                    if draw <= cumulative:
                        parent = neighbor
                        break
                newly_active.append((node, parent))
            if not newly_active:
                break
            for node, parent in newly_active:
                if node not in active:
                    active.add(node)
                    edges.append((parent, node))
        return edges

    def _train_impl(
        self,
        num_seeds: int,
        save_path: Optional[str],
        verbose: bool,
    ) -> "HIMAlgorithm":
        cascades = self._sample_cascades(num_seeds)
        social_edges = sorted(self.graph.edges.keys())
        social_tensor = (
            torch.tensor(social_edges, dtype=torch.long, device=self.device)
            if social_edges
            else torch.empty((0, 2), dtype=torch.long, device=self.device)
        )

        model = self._create_model(self.dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        generator = torch.Generator(device="cpu")
        if self.random_seed is not None:
            generator.manual_seed(self.random_seed)
        else:
            generator.seed()

        model.train()
        last_loss = 0.0
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            batch_count = 0

            if social_tensor.shape[0] > 0:
                permutation = torch.randperm(social_tensor.shape[0], generator=generator)
                for start in range(0, social_tensor.shape[0], self.batch_size):
                    indices = permutation[start:start + self.batch_size]
                    batch = social_tensor[indices]
                    loss = model(batch)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    epoch_loss += float(loss.detach().cpu())
                    batch_count += 1

            if cascades:
                order = torch.randperm(len(cascades), generator=generator).tolist()
                for index in order:
                    cascade = cascades[index]
                    for start in range(0, cascade.shape[0], self.batch_size):
                        batch = cascade[start:start + self.batch_size]
                        loss = model.train_dynamic_embeds(batch)
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        epoch_loss += float(loss.detach().cpu())
                        batch_count += 1

            last_loss = epoch_loss / max(1, batch_count)
            if verbose and (epoch == 0 or epoch == self.epochs - 1 or (epoch + 1) % 10 == 0):
                print(f"[HIM] epoch {epoch + 1}/{self.epochs}, loss={last_loss:.6f}")

        model.eval()
        self.model = model
        if save_path is not None:
            self.save(save_path)
        if verbose:
            print(f"[HIM] training finished, final loss={last_loss:.6f}")
        return self

    def train(
        self,
        num_seeds: Optional[int] = None,
        save_path: Optional[str] = None,
        verbose: Optional[bool] = None,
    ) -> "HIMAlgorithm":
        """Train the HIM model using social edges and sampled propagation cascades.

        Args:
            num_seeds: Number of seeds used when sampling cascades; defaults to ``train_seed_size`` or 10% of nodes.
            save_path: Optional weights save path.
            verbose: Whether to output training logs; defaults to ``verbose`` from initialization.

        Returns:
            HIMAlgorithm: Returns self for method chaining.

        Raises:
            ValueError: Raised when the graph is empty or ``num_seeds`` is invalid.
        """
        num_nodes = self.graph.num_nodes
        if num_nodes == 0:
            raise ValueError("Cannot train the HIM model on an empty graph")
        if num_seeds is None:
            if self.train_seed_size is not None:
                num_seeds = self.train_seed_size
            else:
                num_seeds = max(1, int(round(num_nodes * 0.1)))
        if isinstance(num_seeds, bool) or not isinstance(num_seeds, int) or num_seeds < 1:
            raise ValueError("num_seeds must be a positive integer")
        num_seeds = min(num_seeds, num_nodes)
        if verbose is None:
            verbose = self.verbose

        if self.random_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.random_seed)
                return self._train_impl(num_seeds, save_path, verbose)
        return self._train_impl(num_seeds, save_path, verbose)

    def _ensure_model(self, k: int):
        if self.model is not None:
            return
        if self.weights_path is not None:
            self._load_weights(self.weights_path)
        else:
            num_seeds = self.train_seed_size if self.train_seed_size is not None else k
            self.train(num_seeds=num_seeds)

    def _select_seeds(self, k: int) -> List[int]:
        allowed = list(range(self.graph.num_nodes)) if self.allowed_nodes is None else self.allowed_nodes
        if len(allowed) < k:
            raise ValueError(
                f"Number of available candidate nodes ({len(allowed)}) is less than budget k ({k})"
            )
        if len(allowed) == k:
            return sorted(allowed)
        embeddings = self.model.get_node_embeddings().detach().to("cpu")
        return _select_him_embeddings(
            self.graph,
            embeddings,
            k,
            allowed,
            self.selection_method,
            self.window_size,
            self.curvature,
        )

    def run(self, k: int) -> Set[int]:
        """Run HIM to select k seed nodes.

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

        self._ensure_model(k)
        selected = self._select_seeds(k)
        self.seeds = [int(node) for node in selected]
        return set(self.seeds)
