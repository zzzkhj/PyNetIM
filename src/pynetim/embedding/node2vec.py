"""Node2Vec graph embedding algorithm."""

import random
from typing import List, Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pynetim.graph import IMGraph

from .base import BaseEmbedding


class Node2Vec(BaseEmbedding):
    """Node2Vec graph node embedding algorithm.

    Learns low-dimensional node representations via biased random walks. Combines
    characteristics of BFS and DFS, capturing both homophily and structural
    equivalence of nodes.

    Time complexity: O(num_walks * walk_length * num_nodes)

    Attributes:
        graph: Input graph object.
        dimensions: Embedding dimensions.
        p: Return parameter.
        q: In-out parameter.
        embeddings: Learned node embedding matrix.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.embedding import Node2Vec
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> model = Node2Vec(graph, dimensions=64, p=1, q=1)
        >>> model.train()
        >>> embeddings = model.get_all_embeddings()

    References:
        Grover, A., & Leskovec, J. (2016). node2vec: Scalable Feature Learning
        for Networks. KDD, 855-864.
    """

    def __init__(
        self,
        graph: 'IMGraph',
        dimensions: int = 128,
        walk_length: int = 80,
        num_walks: int = 10,
        p: float = 1.0,
        q: float = 1.0,
        random_seed: Optional[int] = None,
    ):
        """Initialize the Node2Vec model.

        Args:
            graph: IMGraph graph object.
            dimensions: Embedding dimensions. Defaults to 128.
            walk_length: Length of each random walk. Defaults to 80.
            num_walks: Number of walks per node. Defaults to 10.
            p: Return parameter controlling the probability of revisiting the previous node.
               p > 1 reduces the revisit probability, p < 1 increases it. Defaults to 1.0.
            q: In-out parameter controlling the walk direction. q > 1 favors BFS (local),
               q < 1 favors DFS (global). Defaults to 1.0.
            random_seed: Random seed. Defaults to None (use the global seed).
        """
        super().__init__(graph, dimensions, walk_length, num_walks, random_seed)

        import math
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or p <= 0:
            raise ValueError(f"p must be a positive finite number, got: {p}")
        if isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q) or q <= 0:
            raise ValueError(f"q must be a positive finite number, got: {q}")

        self.p = float(p)
        self.q = float(q)
        self._alias_nodes = {}
        self._alias_edges = {}

    def _preprocess_transition_probs(self) -> None:
        """Preprocess transition probabilities, using alias sampling to speed up random walks."""
        self._alias_nodes = {}
        self._alias_edges = {}

        for node in range(self.graph.num_nodes):
            neighbors = list(self.graph.out_neighbors(node))
            if len(neighbors) == 0:
                continue

            weights = []
            for neighbor in neighbors:
                w = self.graph.get_edge_weight(node, neighbor) if self.graph.has_edge(node, neighbor) else 1.0
                weights.append(max(0.0, float(w)))

            total = sum(weights)
            if total <= 0:
                weights = [1.0] * len(neighbors)
                total = float(len(neighbors))
            norm_weights = np.array(weights) / total
            self._alias_nodes[node] = self._create_alias_table(norm_weights, neighbors)

        for node in range(self.graph.num_nodes):
            neighbors = list(self.graph.out_neighbors(node))
            for neighbor in neighbors:
                prev_node = node
                curr_node = neighbor
                self._alias_edges[(prev_node, curr_node)] = self._get_alias_edge(prev_node, curr_node)

    def _get_alias_edge(self, prev_node: int, curr_node: int) -> tuple:
        """Compute the alias sampling table for an edge.

        Args:
            prev_node: Previous node.
            curr_node: Current node.

        Returns:
            tuple: (items, alias, prob)
        """
        neighbors = list(self.graph.out_neighbors(curr_node))
        if len(neighbors) == 0:
            return ([], [], [])

        weights = []
        for neighbor in neighbors:
            w = self.graph.get_edge_weight(curr_node, neighbor) if self.graph.has_edge(curr_node, neighbor) else 1.0

            if neighbor == prev_node:
                w = w / self.p
            elif self.graph.has_edge(neighbor, prev_node) or self.graph.has_edge(prev_node, neighbor):
                w = w
            else:
                w = w / self.q

            weights.append(max(0.0, float(w)))

        total = sum(weights)
        if total <= 0:
            weights = [1.0] * len(neighbors)
            total = float(len(neighbors))
        norm_weights = np.array(weights) / total
        return self._create_alias_table(norm_weights, neighbors)

    def _create_alias_table(self, probs: np.ndarray, items: List) -> tuple:
        """Create an alias sampling table.

        Args:
            probs: Probability distribution.
            items: Corresponding list of elements.

        Returns:
            tuple: (items, alias, prob)
        """
        n = len(probs)
        if n == 0:
            return (items, [], [])

        alias = np.zeros(n, dtype=np.int32)
        prob = np.zeros(n, dtype=np.float64)

        scaled_probs = probs * n
        small = []
        large = []

        for i, p in enumerate(scaled_probs):
            if p < 1.0:
                small.append(i)
            else:
                large.append(i)

        while small and large:
            small_idx = small.pop()
            large_idx = large.pop()

            prob[small_idx] = scaled_probs[small_idx]
            alias[small_idx] = large_idx

            scaled_probs[large_idx] = scaled_probs[large_idx] + scaled_probs[small_idx] - 1.0

            if scaled_probs[large_idx] < 1.0:
                small.append(large_idx)
            else:
                large.append(large_idx)

        while large:
            prob[large.pop()] = 1.0

        while small:
            prob[small.pop()] = 1.0

        return (items, alias, prob)

    def _alias_sample(self, alias_table: tuple) -> int:
        """Sample using the alias method.

        Args:
            alias_table: Alias sampling table.

        Returns:
            int: Sampled result.
        """
        items, alias, prob = alias_table
        n = len(items)

        if n == 0:
            return items[0] if items else -1

        i = self._rng.randint(0, n - 1)
        if self._rng.random() < prob[i]:
            return items[i]
        else:
            return items[alias[i]]

    def _do_walk(self, start_node: int) -> List[int]:
        """Perform a single biased random walk starting from the given node.

        Args:
            start_node: Starting node.

        Returns:
            List[int]: Walk path.
        """
        walk = [start_node]

        while len(walk) < self.walk_length:
            curr_node = walk[-1]
            neighbors = list(self.graph.out_neighbors(curr_node))

            if len(neighbors) == 0:
                break

            if len(walk) == 1:
                if curr_node not in self._alias_nodes:
                    break
                next_node = self._alias_sample(self._alias_nodes[curr_node])
            else:
                prev_node = walk[-2]
                edge_key = (prev_node, curr_node)
                if edge_key not in self._alias_edges:
                    if curr_node not in self._alias_nodes:
                        break
                    next_node = self._alias_sample(self._alias_nodes[curr_node])
                else:
                    next_node = self._alias_sample(self._alias_edges[edge_key])

            if next_node == -1:
                break

            walk.append(next_node)

        return walk

    def train(
        self,
        window_size: int = 10,
        min_count: int = 1,
        epochs: int = 5,
        learning_rate: float = 0.025,
        negative_samples: int = 5,
        backend: str = 'auto',
    ) -> None:
        """Train the Node2Vec model.

        Args:
            window_size: Context window size. Defaults to 10.
            min_count: Nodes appearing fewer times than this are ignored. Defaults to 1.
            epochs: Number of training epochs. Defaults to 5.
            learning_rate: Initial learning rate. Defaults to 0.025.
            negative_samples: Number of negative samples. Defaults to 5.
            backend: Backend implementation; supports 'auto', 'gensim', 'pytorch'.
                     'auto' prefers gensim and falls back to pytorch if unavailable. Defaults to 'auto'.
        """
        self._preprocess_transition_probs()
        self._generate_walks()
        self._train_skipgram(window_size, min_count, epochs, learning_rate, negative_samples, backend)
