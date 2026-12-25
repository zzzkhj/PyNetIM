"""Inf2Vec social influence embedding algorithm."""

import random
import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pynetim.graph import IMGraph

from .base import BaseEmbedding, _get_effective_seed


class Inf2Vec(BaseEmbedding):
    """Inf2Vec social influence embedding algorithm.

    Learns influence embedding representations of nodes from diffusion cascade data.
    Unlike Node2Vec/DeepWalk, Inf2Vec uses not only network structure but also
    diffusion cascade information to capture influence relationships between nodes.

    Each node has two embedding vectors:
        - Source embedding S_u: node u's ability to influence others
        - Target embedding T_u: node u's tendency to be influenced by others

    Algorithm flow:
        1. Extract influence propagation networks from diffusion cascades
        2. Perform random walks on the propagation networks to generate influence contexts
        3. Combine with global user similarity contexts (optional)
        4. Train node embeddings using Skip-gram (with separate Source/Target)

    Attributes:
        graph: Input graph object.
        dimensions: Embedding dimensions.
        source_embeddings: Source embedding matrix (influence ability).
        target_embeddings: Target embedding matrix (tendency to be influenced).
        embeddings: Combined embedding matrix (Source + Target concatenated).

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.embedding import Inf2Vec
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> cascades = [[0, 1, 3], [2, 4, 5, 1]]
        >>> model = Inf2Vec(graph, cascades, dimensions=64)
        >>> model.train()
        >>> source_emb = model.get_source_embedding(0)
        >>> target_emb = model.get_target_embedding(0)

    References:
        Feng, S., Cong, G., Khan, A., Li, X., Liu, Y., & Chee, Y. M. (2018).
        Inf2vec: Latent Representation Model for Social Influence Embedding.
        IEEE 34th International Conference on Data Engineering (ICDE), 946-957.
    """

    def __init__(
        self,
        graph: 'IMGraph',
        cascades: Optional[List[List[int]]] = None,
        dimensions: int = 128,
        walk_length: int = 80,
        num_walks: int = 10,
        restart_prob: float = 0.5,
        alpha: float = 0.5,
        random_seed: Optional[int] = None,
    ):
        """Initialize the Inf2Vec model.

        Args:
            graph: IMGraph graph object.
            cascades: List of diffusion cascades; each cascade is a list of node IDs
                      ordered chronologically (the first is the initiator). If None,
                      contexts are generated from network structure only. Defaults to None.
            dimensions: Embedding dimensions. Defaults to 128.
            walk_length: Length of each random walk. Defaults to 80.
            num_walks: Number of walks per node. Defaults to 10.
            restart_prob: Random walk restart probability. Defaults to 0.5.
            alpha: Mixing weight between local influence contexts and global similarity contexts;
                   0 means local only, 1 means global only. Defaults to 0.5.
            random_seed: Random seed. Defaults to None (use the global seed).
        """
        super().__init__(graph, dimensions, walk_length, num_walks, random_seed)

        if isinstance(restart_prob, bool) or not isinstance(restart_prob, (int, float)) or not math.isfinite(restart_prob) or not 0 <= restart_prob <= 1:
            raise ValueError(f"restart_prob must be in [0, 1], got: {restart_prob}")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError(f"alpha must be in [0, 1], got: {alpha}")

        self.cascades = cascades or []
        self.restart_prob = float(restart_prob)
        self.alpha = float(alpha)

        self.source_embeddings: Optional[np.ndarray] = None
        self.target_embeddings: Optional[np.ndarray] = None
        self.embeddings: Optional[np.ndarray] = None

        self._propagation_nets: List[Dict[int, List[int]]] = []
        self._user_similarity: Dict[int, List[int]] = {}

    def _extract_propagation_networks(self) -> None:
        """Extract influence propagation networks from diffusion cascades.

        For each cascade, infer influence relationships between nodes based on
        network topology and chronological order. If node j is activated after
        node i in the cascade and an edge i -> j exists in the network, then
        i is considered to influence j.
        """
        self._propagation_nets = []

        for cascade in self.cascades:
            if len(cascade) < 2:
                continue

            active_set = set()
            prop_net: Dict[int, List[int]] = defaultdict(list)

            for i, node_u in enumerate(cascade):
                active_set.add(node_u)
                for node_v in cascade[i + 1:]:
                    if self.graph.has_edge(node_u, node_v):
                        if node_v not in prop_net[node_u]:
                            prop_net[node_u].append(node_v)

            self._propagation_nets.append(dict(prop_net))

    def _compute_user_similarity(self) -> None:
        """Compute global user similarity contexts.

        Build user interest similarity from node co-occurrence in diffusion
        cascades. The more often two nodes appear in the same cascade, the more
        similar their interests are.
        """
        co_occurrence: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))

        for cascade in self.cascades:
            if len(cascade) < 2:
                continue
            cascade_set = list(set(cascade))
            for i in range(len(cascade_set)):
                for j in range(i + 1, len(cascade_set)):
                    u, v = cascade_set[i], cascade_set[j]
                    co_occurrence[u][v] += 1
                    co_occurrence[v][u] += 1

        self._user_similarity = {}
        for node in range(self.graph.num_nodes):
            if node in co_occurrence:
                sorted_sim = sorted(
                    co_occurrence[node].items(),
                    key=lambda x: x[1],
                    reverse=True,
                )
                self._user_similarity[node] = [n for n, _ in sorted_sim]

    def _do_rwr(
        self,
        start_node: int,
        prop_net: Dict[int, List[int]],
    ) -> List[int]:
        """Perform a random walk with restarts on an influence propagation network.

        Args:
            start_node: Starting node.
            prop_net: Influence propagation network (adjacency list).

        Returns:
            List[int]: Walk path.
        """
        walk = [start_node]
        current = start_node

        for _ in range(self.walk_length - 1):
            if self._rng.random() < self.restart_prob:
                current = start_node
            else:
                neighbors = prop_net.get(current, [])
                if len(neighbors) == 0:
                    neighbors = list(self.graph.out_neighbors(current))

                if len(neighbors) == 0:
                    break

                current = self._rng.choice(neighbors)

            walk.append(current)

        return walk

    def _generate_local_contexts(self) -> List[List[int]]:
        """Generate local influence contexts (from random walks on propagation networks).

        Returns:
            List[List[int]]: List of walk sequences.
        """
        walks = []

        for _ in range(self.num_walks):
            for prop_net in self._propagation_nets:
                all_nodes = set()
                for u, neighbors in prop_net.items():
                    all_nodes.add(u)
                    all_nodes.update(neighbors)

                nodes = list(all_nodes)
                self._rng.shuffle(nodes)

                for node in nodes:
                    walk = self._do_rwr(node, prop_net)
                    if len(walk) > 1:
                        walks.append(walk)

        return walks

    def _generate_global_contexts(self) -> List[List[int]]:
        """Generate global user similarity contexts.

        For each node, pair it with its similar nodes to form context pairs.

        Returns:
            List[List[int]]: List of context sequences.
        """
        walks = []

        for node, similar_nodes in self._user_similarity.items():
            if len(similar_nodes) == 0:
                continue

            for _ in range(self.num_walks):
                walk = [node]
                remaining = self.walk_length - 1
                sample_size = min(remaining, len(similar_nodes))
                sampled = self._rng.sample(similar_nodes, sample_size)
                walk.extend(sampled)

                if len(walk) > 1:
                    walks.append(walk)

        return walks

    def _do_walk(self, start_node: int) -> List[int]:
        """Perform a random walk starting from the given node (using graph structure as fallback).

        When there is no cascade data, falls back to random walks on the original graph.

        Args:
            start_node: Starting node.

        Returns:
            List[int]: Walk path.
        """
        walk = [start_node]

        for _ in range(self.walk_length - 1):
            current = walk[-1]
            neighbors = list(self.graph.out_neighbors(current))

            if len(neighbors) == 0:
                break

            if self._rng.random() < self.restart_prob:
                walk.append(start_node)
            else:
                walk.append(self._rng.choice(neighbors))

        return walk

    def _generate_walks(self) -> None:
        """Generate all random walk sequences.

        Combines local influence contexts and global user similarity contexts.
        """
        self._walks = []

        if len(self._propagation_nets) > 0:
            if self.alpha >= 1.0:
                self._walks.extend(self._generate_global_contexts())
            elif self.alpha <= 0.0:
                self._walks.extend(self._generate_local_contexts())
            else:
                local_walks = self._generate_local_contexts()
                self._walks.extend(local_walks)
                global_walks = self._generate_global_contexts()
                n_local = len(local_walks)
                n_global = len(global_walks)

                if n_local > 0 and n_global > 0:
                    n_keep_global = int(n_local * self.alpha / (1.0 - self.alpha + 1e-10))
                    n_keep_global = min(n_keep_global, n_global)
                    if n_keep_global > 0:
                        self._walks.extend(self._rng.sample(global_walks, n_keep_global))
                elif n_local == 0 and n_global > 0:
                    self._walks.extend(global_walks)
        else:
            for _ in range(self.num_walks):
                nodes = list(range(self.graph.num_nodes))
                self._rng.shuffle(nodes)
                for node in nodes:
                    walk = self._do_walk(node)
                    if len(walk) > 1:
                        self._walks.append(walk)

        if len(self._walks) == 0:
            for _ in range(self.num_walks):
                nodes = list(range(self.graph.num_nodes))
                self._rng.shuffle(nodes)
                for node in nodes:
                    walk = self._do_walk(node)
                    if len(walk) > 1:
                        self._walks.append(walk)

    def train(
        self,
        window_size: int = 10,
        min_count: int = 1,
        epochs: int = 5,
        learning_rate: float = 0.025,
        negative_samples: int = 5,
        backend: str = 'auto',
    ) -> None:
        """Train the Inf2Vec model.

        Args:
            window_size: Context window size. Defaults to 10.
            min_count: Nodes appearing fewer times than this are ignored. Defaults to 1.
            epochs: Number of training epochs. Defaults to 5.
            learning_rate: Initial learning rate. Defaults to 0.025.
            negative_samples: Number of negative samples. Defaults to 5.
            backend: Backend implementation; supports 'auto', 'gensim', 'pytorch'.
                     'auto' prefers gensim and falls back to pytorch if unavailable. Defaults to 'auto'.
        """
        self._extract_propagation_networks()

        if len(self.cascades) > 0:
            self._compute_user_similarity()

        self._generate_walks()

        if len(self._walks) == 0:
            num_nodes = self.graph.num_nodes
            self.source_embeddings = np.zeros((num_nodes, self.dimensions))
            self.target_embeddings = np.zeros((num_nodes, self.dimensions))
            self.embeddings = np.zeros((num_nodes, self.dimensions * 2))
            return

        if backend == 'auto':
            try:
                import gensim
                backend = 'gensim'
            except ImportError:
                backend = 'pytorch'

        if backend == 'gensim':
            self._train_gensim_inf2vec(
                window_size, min_count, epochs, learning_rate, negative_samples
            )
        elif backend == 'pytorch':
            self._train_pytorch_inf2vec(
                window_size, epochs, learning_rate, negative_samples
            )
        else:
            raise ValueError(
                f"Unsupported backend: {backend}; choose 'gensim' or 'pytorch'"
            )

    def _train_gensim_inf2vec(
        self,
        window_size: int,
        min_count: int,
        epochs: int,
        learning_rate: float,
        negative_samples: int,
    ) -> None:
        """Train Inf2Vec with gensim (separate Source/Target embeddings).

        Uses Word2Vec's input weights as Source embeddings and output weights as
        Target embeddings.
        """
        try:
            from gensim.models import Word2Vec
        except ImportError:
            raise ImportError(
                "gensim is not installed. Install it with 'pip install gensim', "
                "or train with backend='pytorch'."
            )

        walks_str = [[str(node) for node in walk] for walk in self._walks]

        model = Word2Vec(
            sentences=walks_str,
            vector_size=self.dimensions,
            window=window_size,
            min_count=min_count,
            sg=1,
            workers=1,
            epochs=epochs,
            alpha=learning_rate,
            negative=negative_samples,
            seed=self.random_seed if self.random_seed is not None else 1,
        )

        num_nodes = self.graph.num_nodes
        self.source_embeddings = np.zeros((num_nodes, self.dimensions))
        self.target_embeddings = np.zeros((num_nodes, self.dimensions))

        for node in range(num_nodes):
            node_str = str(node)
            if node_str in model.wv:
                self.source_embeddings[node] = model.wv[node_str]

        try:
            for node in range(num_nodes):
                node_str = str(node)
                if node_str in model.wv.key_to_index:
                    idx = model.wv.key_to_index[node_str]
                    if hasattr(model, 'syn1neg') and model.syn1neg is not None:
                        self.target_embeddings[node] = model.syn1neg[idx]
                    elif hasattr(model.wv, 'vectors_norm'):
                        self.target_embeddings[node] = model.wv.vectors_norm[idx]
                    else:
                        self.target_embeddings[node] = model.wv[node_str]
        except (AttributeError, KeyError, IndexError):
            self.target_embeddings = self.source_embeddings.copy()

        self.embeddings = np.concatenate(
            [self.source_embeddings, self.target_embeddings], axis=1
        )

    def _train_pytorch_inf2vec(
        self,
        window_size: int,
        epochs: int,
        learning_rate: float,
        negative_samples: int,
    ) -> None:
        """Train Inf2Vec with PyTorch (separate Source/Target embeddings).

        Implements the NCE loss, where Source embeddings and Target embeddings
        correspond to the input and output weight matrices of Skip-gram respectively.
        """
        import random
        import warnings

        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim
        except ImportError:
            raise ImportError(
                "PyTorch is not installed. Install it with 'pip install torch', "
                "or train with backend='gensim'."
            )

        vocab_size = self.graph.num_nodes
        embed_dim = self.dimensions

        class Inf2VecModel(nn.Module):
            """PyTorch dual-embedding (Source/Target) training model for Inf2Vec (internal use)."""

            def __init__(self, vocab_size, embed_dim):
                super().__init__()
                self.source_embed = nn.Embedding(vocab_size, embed_dim)
                self.target_embed = nn.Embedding(vocab_size, embed_dim)
                self.source_bias = nn.Parameter(torch.zeros(vocab_size))
                self.target_bias = nn.Parameter(torch.zeros(vocab_size))

                nn.init.uniform_(self.source_embed.weight, -1.0 / embed_dim, 1.0 / embed_dim)
                std = 1.0 / math.sqrt(embed_dim)
                nn.init.normal_(self.target_embed.weight, 0, std)

            def forward(self, source, target, neg_targets):
                """Compute the Inf2Vec negative sampling loss for a batch.

                Args:
                    source: Tensor of source node indices.
                    target: Tensor of target node indices.
                    neg_targets: Tensor of negative target node indices.

                Returns:
                    torch.Tensor: Mean loss over the batch.
                """
                source_emb = self.source_embed(source)
                target_emb = self.target_embed(target)
                neg_emb = self.target_embed(neg_targets)

                source_bias = self.source_bias[source]
                target_bias = self.target_bias[target]

                pos_score = torch.sum(source_emb * target_emb, dim=1) + source_bias + target_bias
                pos_score = torch.clamp(pos_score, -10, 10)
                pos_loss = -torch.nn.functional.logsigmoid(pos_score)

                neg_bias = self.target_bias[neg_targets]
                neg_score = torch.bmm(neg_emb, source_emb.unsqueeze(2)).squeeze(2) + neg_bias
                neg_score = torch.clamp(neg_score, -10, 10)
                neg_loss = -torch.nn.functional.logsigmoid(-neg_score)
                neg_loss = torch.sum(neg_loss, dim=1)

                return torch.mean(pos_loss + neg_loss)

        training_data = []
        for walk in self._walks:
            for i, source in enumerate(walk):
                start = max(0, i - window_size)
                end = min(len(walk), i + window_size + 1)
                for j in range(start, end):
                    if i != j:
                        training_data.append((source, walk[j]))

        if len(training_data) == 0:
            warnings.warn("No training data was generated; please check the graph structure or cascade data.")
            self.source_embeddings = np.zeros((vocab_size, embed_dim))
            self.target_embeddings = np.zeros((vocab_size, embed_dim))
            self.embeddings = np.zeros((vocab_size, embed_dim * 2))
            return

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.random_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.random_seed)
                model = Inf2VecModel(vocab_size, embed_dim).to(device)
        else:
            model = Inf2VecModel(vocab_size, embed_dim).to(device)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        generator = torch.Generator(device=device)
        if self.random_seed is not None:
            generator.manual_seed(self.random_seed)
        else:
            generator.seed()

        batch_size = 512
        for epoch in range(epochs):
            self._rng.shuffle(training_data)
            total_loss = 0.0
            num_batches = 0

            for i in range(0, len(training_data), batch_size):
                batch = training_data[i:i + batch_size]

                sources = torch.tensor(
                    [x[0] for x in batch], dtype=torch.long, device=device
                )
                targets = torch.tensor(
                    [x[1] for x in batch], dtype=torch.long, device=device
                )
                neg_targets = torch.randint(
                    0, vocab_size,
                    (len(batch), negative_samples),
                    dtype=torch.long,
                    device=device,
                    generator=generator,
                )

                optimizer.zero_grad()
                loss = model(sources, targets, neg_targets)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / max(num_batches, 1)

        self.source_embeddings = model.source_embed.weight.detach().cpu().numpy()
        self.target_embeddings = model.target_embed.weight.detach().cpu().numpy()
        self.embeddings = np.concatenate(
            [self.source_embeddings, self.target_embeddings], axis=1
        )

    @staticmethod
    def _validate_node_index(node: int, num_nodes: int) -> None:
        if isinstance(node, bool) or not isinstance(node, int):
            raise TypeError("node must be an integer")
        if not 0 <= node < num_nodes:
            raise ValueError(f"Node index out of range: node={node}, num_nodes={num_nodes}")

    def get_source_embedding(self, node: int) -> np.ndarray:
        """Get the source embedding vector of the specified node (influence ability).

        Args:
            node: Node ID.

        Returns:
            np.ndarray: Source embedding vector of the node.

        Raises:
            ValueError: The model has not been trained or the node index is out of range.
            TypeError: The node is not an integer.
        """
        if self.source_embeddings is None:
            raise ValueError("Model has not been trained; call train() first.")
        self._validate_node_index(node, self.source_embeddings.shape[0])
        return self.source_embeddings[node]

    def get_target_embedding(self, node: int) -> np.ndarray:
        """Get the target embedding vector of the specified node (tendency to be influenced).

        Args:
            node: Node ID.

        Returns:
            np.ndarray: Target embedding vector of the node.

        Raises:
            ValueError: The model has not been trained or the node index is out of range.
            TypeError: The node is not an integer.
        """
        if self.target_embeddings is None:
            raise ValueError("Model has not been trained; call train() first.")
        self._validate_node_index(node, self.target_embeddings.shape[0])
        return self.target_embeddings[node]

    def get_influence_probability(self, source: int, target: int) -> float:
        """Compute the influence probability from node source to node target.

        Computed with a softmax-normalized dot product:
        P(target | source) = exp(S_source · T_target) / Z

        Args:
            source: Source node ID.
            target: Target node ID.

        Returns:
            float: Influence probability.

        Raises:
            ValueError: The model has not been trained or the node index is out of range.
            TypeError: The node is not an integer.
        """
        if self.source_embeddings is None or self.target_embeddings is None:
            raise ValueError("Model has not been trained; call train() first.")
        self._validate_node_index(source, self.source_embeddings.shape[0])
        self._validate_node_index(target, self.target_embeddings.shape[0])

        s_emb = self.source_embeddings[source]
        t_emb = self.target_embeddings[target]

        dot_product = np.dot(s_emb, t_emb)

        neighbors = list(self.graph.out_neighbors(source))
        if len(neighbors) == 0:
            return 0.0

        all_dots = []
        for neighbor in neighbors:
            t_neighbor = self.target_embeddings[neighbor]
            all_dots.append(np.dot(s_emb, t_neighbor))

        max_dot = max(all_dots)
        exp_dots = [math.exp(d - max_dot) for d in all_dots]
        sum_exp = sum(exp_dots)

        target_dot = dot_product
        if target in neighbors:
            idx = neighbors.index(target)
            prob = exp_dots[idx] / sum_exp
        else:
            prob = math.exp(target_dot - max_dot) / sum_exp
        return float(min(1.0, max(0.0, prob)))

    def get_influence_weights(self) -> Dict[Tuple[int, int], float]:
        """Compute influence weights for all edges.

        Uses S_u · T_v to compute the influence weight of each edge, normalized
        per outgoing neighborhood.

        Returns:
            Dict[Tuple[int, int], float]: Mapping from edge to influence weight.

        Raises:
            ValueError: The model has not been trained.
        """
        if self.source_embeddings is None or self.target_embeddings is None:
            raise ValueError("Model has not been trained; call train() first.")

        result: Dict[Tuple[int, int], float] = {}

        for u in range(self.graph.num_nodes):
            neighbors = list(self.graph.out_neighbors(u))
            if not neighbors:
                continue
            dots = [
                float(np.dot(self.source_embeddings[u], self.target_embeddings[v]))
                for v in neighbors
            ]
            max_dot = max(dots)
            exps = [math.exp(d - max_dot) for d in dots]
            total = sum(exps)
            if total <= 0:
                continue
            for v, e in zip(neighbors, exps):
                result[(u, v)] = e / total

        return result

    def get_embedding(self, node: int) -> np.ndarray:
        """Get the combined embedding vector of the specified node (Source + Target concatenated).

        Args:
            node: Node ID.

        Returns:
            np.ndarray: Combined embedding vector of the node, with dimension 2 * dimensions.

        Raises:
            ValueError: The model has not been trained or the node index is out of range.
            TypeError: The node is not an integer.
        """
        if self.embeddings is None:
            raise ValueError("Model has not been trained; call train() first.")
        self._validate_node_index(node, self.embeddings.shape[0])
        return self.embeddings[node]

    def get_all_embeddings(self) -> np.ndarray:
        """Get the combined embedding matrix of all nodes.

        Returns:
            np.ndarray: Combined embedding matrix of shape (num_nodes, 2 * dimensions).
        """
        if self.embeddings is None:
            raise ValueError("Model has not been trained; call train() first.")
        return self.embeddings

    def most_similar(self, node: int, topn: int = 10) -> List[tuple]:
        """Find the nodes most similar to the specified node (based on source embeddings).

        Args:
            node: Target node ID.
            topn: Number of similar nodes to return. Defaults to 10.

        Returns:
            List[tuple]: List of similar nodes, each as (node_id, similarity).

        Raises:
            ValueError: The model has not been trained or the node index is out of range.
            TypeError: The node or topn is not an integer.
        """
        if self.source_embeddings is None:
            raise ValueError("Model has not been trained; call train() first.")
        self._validate_node_index(node, self.source_embeddings.shape[0])
        if isinstance(topn, bool) or not isinstance(topn, int):
            raise TypeError("topn must be an integer")
        if topn <= 0 or self.source_embeddings.shape[0] <= 1:
            return []

        node_vec = self.source_embeddings[node]

        norms = np.linalg.norm(self.source_embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normalized = self.source_embeddings / norms

        node_norm = node_vec / (np.linalg.norm(node_vec) + 1e-10)
        similarities = np.dot(normalized, node_norm)

        order = np.argsort(-similarities, kind='stable')
        result = []
        for idx in order:
            if int(idx) == node:
                continue
            result.append((int(idx), float(similarities[idx])))
            if len(result) >= topn:
                break
        return result
