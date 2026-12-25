"""Base class for graph embedding algorithms."""

from abc import ABC, abstractmethod
from typing import List, Optional, TYPE_CHECKING
import random

import numpy as np

if TYPE_CHECKING:
    from pynetim.graph import IMGraph


def _get_effective_seed(local_seed: Optional[int] = None) -> Optional[int]:
    """Get the effective seed: local > global > None."""
    if local_seed is not None:
        return local_seed
    from pynetim.random import get_random_seed
    return get_random_seed()


class BaseEmbedding(ABC):
    """Base class for graph embedding algorithms.

    Abstract base class for all graph embedding algorithms, defining a common interface.

    Attributes:
        graph: Input graph object.
        dimensions: Embedding dimensions.
        embeddings: Learned node embedding matrix.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.embedding import Node2Vec
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> model = Node2Vec(graph, dimensions=64)
        >>> model.train()
        >>> embeddings = model.get_all_embeddings()
    """

    def __init__(
        self,
        graph: 'IMGraph',
        dimensions: int = 128,
        walk_length: int = 80,
        num_walks: int = 10,
        random_seed: Optional[int] = None,
    ):
        """Initialize the embedding model.

        Args:
            graph: IMGraph graph object.
            dimensions: Embedding dimensions. Defaults to 128.
            walk_length: Length of each random walk. Defaults to 80.
            num_walks: Number of walks per node. Defaults to 10.
            random_seed: Random seed. Defaults to None (use the global seed).
        """
        for name, value in (
            ("dimensions", dimensions),
            ("walk_length", walk_length),
            ("num_walks", num_walks),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got: {value}")
        if random_seed is not None and (
            isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0
        ):
            raise ValueError("random_seed must be a non-negative integer or None")

        self.graph = graph
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.random_seed = _get_effective_seed(random_seed)
        self.embeddings: Optional[np.ndarray] = None
        self._walks: List[List[int]] = []
        self._rng = random.Random(self.random_seed)

    @abstractmethod
    def _do_walk(self, start_node: int) -> List[int]:
        """Perform a single random walk starting from the given node.

        Args:
            start_node: Starting node.

        Returns:
            List[int]: Walk path.
        """
        pass

    @abstractmethod
    def train(
        self,
        window_size: int = 10,
        min_count: int = 1,
        epochs: int = 5,
        learning_rate: float = 0.025,
        negative_samples: int = 5,
        backend: str = 'auto',
    ) -> None:
        """Train the embedding model.

        Args:
            window_size: Context window size. Defaults to 10.
            min_count: Nodes appearing fewer times than this are ignored. Defaults to 1.
            epochs: Number of training epochs. Defaults to 5.
            learning_rate: Initial learning rate. Defaults to 0.025.
            negative_samples: Number of negative samples. Defaults to 5.
            backend: Backend implementation; supports 'auto', 'gensim', 'pytorch'.
        """
        pass

    def _generate_walks(self) -> None:
        """Generate all random walk sequences."""
        self._walks = []
        nodes = list(range(self.graph.num_nodes))

        for _ in range(self.num_walks):
            self._rng.shuffle(nodes)
            for node in nodes:
                walk = self._do_walk(node)
                if len(walk) > 1:
                    self._walks.append(walk)

    def _train_skipgram(
        self,
        window_size: int,
        min_count: int,
        epochs: int,
        learning_rate: float,
        negative_samples: int,
        backend: str,
    ) -> None:
        """Train embeddings with the Skip-gram model.

        Args:
            window_size: Context window size.
            min_count: Minimum occurrence count.
            epochs: Number of training epochs.
            learning_rate: Learning rate.
            negative_samples: Number of negative samples.
            backend: Backend implementation.
        """
        import random
        import warnings

        if self.graph.num_nodes == 0:
            self.embeddings = np.zeros((0, self.dimensions))
            return
        if len(self._walks) == 0:
            self.embeddings = np.zeros((self.graph.num_nodes, self.dimensions))
            return

        if backend == 'auto':
            try:
                import gensim
                backend = 'gensim'
            except ImportError:
                backend = 'pytorch'

        if backend == 'gensim':
            self._train_gensim(window_size, min_count, epochs, learning_rate, negative_samples)
        elif backend == 'pytorch':
            self._train_pytorch(window_size, epochs, learning_rate, negative_samples)
        else:
            raise ValueError(f"Unsupported backend: {backend}; choose 'gensim' or 'pytorch'")

    def _train_gensim(
        self,
        window_size: int,
        min_count: int,
        epochs: int,
        learning_rate: float,
        negative_samples: int,
    ) -> None:
        """Train with gensim's Word2Vec."""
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

        self.embeddings = np.zeros((self.graph.num_nodes, self.dimensions))
        for node in range(self.graph.num_nodes):
            node_str = str(node)
            if node_str in model.wv:
                self.embeddings[node] = model.wv[node_str]

    def _train_pytorch(
        self,
        window_size: int,
        epochs: int,
        learning_rate: float,
        negative_samples: int,
    ) -> None:
        """Train Skip-gram with a PyTorch implementation."""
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

        class SkipGram(nn.Module):
            """Skip-gram with negative sampling training model (internal use)."""

            def __init__(self, vocab_size, embed_dim):
                super().__init__()
                self.in_embed = nn.Embedding(vocab_size, embed_dim)
                self.out_embed = nn.Embedding(vocab_size, embed_dim)

                nn.init.xavier_uniform_(self.in_embed.weight)
                nn.init.xavier_uniform_(self.out_embed.weight)

            def forward(self, center, context, neg_samples):
                """Compute the skip-gram negative sampling loss for a batch.

                Args:
                    center: Tensor of center node indices.
                    context: Tensor of context node indices.
                    neg_samples: Tensor of negative sample node indices.

                Returns:
                    torch.Tensor: Mean loss over the batch.
                """
                center_embed = self.in_embed(center)
                context_embed = self.out_embed(context)
                neg_embed = self.out_embed(neg_samples)

                pos_score = torch.sum(center_embed * context_embed, dim=1)
                pos_score = torch.clamp(pos_score, -10, 10)
                pos_score = -torch.nn.functional.logsigmoid(pos_score)

                neg_score = torch.bmm(neg_embed, center_embed.unsqueeze(2)).squeeze(2)
                neg_score = torch.clamp(neg_score, -10, 10)
                neg_score = -torch.nn.functional.logsigmoid(-neg_score)
                neg_score = torch.sum(neg_score, dim=1)

                return torch.mean(pos_score + neg_score)

        training_data = []
        for walk in self._walks:
            for i, center in enumerate(walk):
                start = max(0, i - window_size)
                end = min(len(walk), i + window_size + 1)
                for j in range(start, end):
                    if i != j:
                        training_data.append((center, walk[j]))

        if len(training_data) == 0:
            warnings.warn("No training data was generated; please check the graph structure.")
            self.embeddings = np.zeros((vocab_size, self.dimensions))
            return

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.random_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.random_seed)
                model = SkipGram(vocab_size, self.dimensions).to(device)
        else:
            model = SkipGram(vocab_size, self.dimensions).to(device)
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

                centers = torch.tensor([x[0] for x in batch], dtype=torch.long, device=device)
                contexts = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)

                neg_samples_tensor = torch.randint(
                    0, vocab_size,
                    (len(batch), negative_samples),
                    dtype=torch.long,
                    device=device,
                    generator=generator,
                )

                optimizer.zero_grad()
                loss = model(centers, contexts, neg_samples_tensor)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / max(num_batches, 1)

        self.embeddings = model.in_embed.weight.detach().cpu().numpy()

    def get_embedding(self, node: int) -> np.ndarray:
        """Get the embedding vector of the specified node.

        Args:
            node: Node ID.

        Returns:
            np.ndarray: Embedding vector of the node.

        Raises:
            ValueError: The model has not been trained.
        """
        if self.embeddings is None:
            raise ValueError("Model has not been trained; call train() first.")
        if isinstance(node, bool) or not isinstance(node, int):
            raise TypeError("node must be an integer")
        if not 0 <= node < self.embeddings.shape[0]:
            raise ValueError(
                f"Node index out of range: node={node}, num_nodes={self.embeddings.shape[0]}"
            )
        return self.embeddings[node]

    def get_all_embeddings(self) -> np.ndarray:
        """Get the embedding matrix of all nodes.

        Returns:
            np.ndarray: Embedding matrix of shape (num_nodes, dimensions).

        Raises:
            ValueError: The model has not been trained.
        """
        if self.embeddings is None:
            raise ValueError("Model has not been trained; call train() first.")
        return self.embeddings

    def most_similar(self, node: int, topn: int = 10) -> List[tuple]:
        """Find the nodes most similar to the specified node.

        Args:
            node: Target node ID.
            topn: Number of similar nodes to return. Defaults to 10.

        Returns:
            List[tuple]: List of similar nodes, each as (node_id, similarity).

        Raises:
            ValueError: The model has not been trained.
        """
        if self.embeddings is None:
            raise ValueError("Model has not been trained; call train() first.")
        if isinstance(node, bool) or not isinstance(node, int):
            raise TypeError("node must be an integer")
        if not 0 <= node < self.embeddings.shape[0]:
            raise ValueError(
                f"Node index out of range: node={node}, num_nodes={self.embeddings.shape[0]}"
            )
        if isinstance(topn, bool) or not isinstance(topn, int):
            raise TypeError("topn must be an integer")
        if topn <= 0 or self.embeddings.shape[0] <= 1:
            return []

        node_vec = self.embeddings[node]

        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normalized = self.embeddings / norms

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
