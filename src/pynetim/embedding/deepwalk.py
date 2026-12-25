"""DeepWalk graph embedding algorithm."""

import random
from typing import List, Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pynetim.graph import IMGraph

from .base import BaseEmbedding


class DeepWalk(BaseEmbedding):
    """DeepWalk graph node embedding algorithm.

    Learns low-dimensional node representations via uniform random walks. Nodes are
    treated as "words" and walk sequences as "sentences", and a Skip-gram model is
    used to learn node embeddings.

    DeepWalk is a special case of Node2Vec (p=1, q=1) that does not use biased sampling.

    Time complexity: O(num_walks * walk_length * num_nodes)

    Attributes:
        graph: Input graph object.
        dimensions: Embedding dimensions.
        embeddings: Learned node embedding matrix.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.embedding import DeepWalk
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> model = DeepWalk(graph, dimensions=64)
        >>> model.train()
        >>> embeddings = model.get_all_embeddings()

    References:
        Perozzi, B., Al-Rfou, R., & Skiena, S. (2014). DeepWalk: Online Learning
        of Social Representations. KDD, 701-710.
    """

    def __init__(
        self,
        graph: 'IMGraph',
        dimensions: int = 128,
        walk_length: int = 80,
        num_walks: int = 10,
        random_seed: Optional[int] = None,
    ):
        """Initialize the DeepWalk model.

        Args:
            graph: IMGraph graph object.
            dimensions: Embedding dimensions. Defaults to 128.
            walk_length: Length of each random walk. Defaults to 80.
            num_walks: Number of walks per node. Defaults to 10.
            random_seed: Random seed. Defaults to None (use the global seed).
        """
        super().__init__(graph, dimensions, walk_length, num_walks, random_seed)

    def _do_walk(self, start_node: int) -> List[int]:
        """Perform a single uniform random walk starting from the given node.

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

            next_node = self._rng.choice(neighbors)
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
        """Train the DeepWalk model.

        Args:
            window_size: Context window size. Defaults to 10.
            min_count: Nodes appearing fewer times than this are ignored. Defaults to 1.
            epochs: Number of training epochs. Defaults to 5.
            learning_rate: Initial learning rate. Defaults to 0.025.
            negative_samples: Number of negative samples. Defaults to 5.
            backend: Backend implementation; supports 'auto', 'gensim', 'pytorch'.
                     'auto' prefers gensim and falls back to pytorch if unavailable. Defaults to 'auto'.
        """
        self._generate_walks()
        self._train_skipgram(window_size, min_count, epochs, learning_rate, negative_samples, backend)
