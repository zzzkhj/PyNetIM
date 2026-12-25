"""IMInfector influence maximization algorithm.

An embedding-based influence maximization algorithm that uses Source/Target
embeddings learned by Inf2Vec to compute the influence probability matrix and
selects seed nodes via a greedy strategy.
"""

from typing import Dict, List, Optional, Set, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ...graph import IMGraph
    from ...embedding.inf2vec import Inf2Vec

from ..base_algorithm import BaseAlgorithm


class IMInfectorAlgorithm(BaseAlgorithm):
    """IMInfector influence maximization algorithm.

    Based on the learned Source/Target embedding representations, computes the
    influence probability matrix D = softmax(S · T^T) and selects seed nodes
    using a greedy strategy. Each candidate seed's budget (number of influenced
    nodes) is determined by the L2 norm of its Source embedding.

    Usage:
        1. First train embeddings with Inf2Vec
        2. Pass the trained Inf2Vec model to this algorithm
        3. Call run(k) to select seeds

    Attributes:
        graph: Input graph object.
        source_embeddings: Source embedding matrix.
        target_embeddings: Target embedding matrix.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.embedding import Inf2Vec
        >>> from pynetim.algorithms import IMInfectorAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> cascades = [[0, 1, 3], [2, 4, 5, 1]]
        >>> inf2vec = Inf2Vec(graph, cascades=cascades, dimensions=64)
        >>> inf2vec.train()
        >>>
        >>> algo = IMInfectorAlgorithm(graph, inf2vec_model=inf2vec)
        >>> seeds = algo.run(k=5)

    References:
        Panagopoulos, G., Malliaros, F., & Vazirgiannis, M. (2020).
        Multi-task Learning for Influence Estimation and Maximization.
        IEEE Transactions on Knowledge and Data Engineering.

        Panagopoulos, G., Malliaros, F. D., & Vazirgiannis, M. (2020).
        Influence Maximization Using Influence and Susceptibility Embeddings.
        Proceedings of the International AAAI Conference on Web and Social Media,
        14, 511-521.
    """

    def __init__(
        self,
        graph: 'IMGraph',
        inf2vec_model: Optional['Inf2Vec'] = None,
        source_embeddings: Optional[np.ndarray] = None,
        target_embeddings: Optional[np.ndarray] = None,
        diffusion_model: Optional[str] = None,
    ):
        """Initialize the IMInfector algorithm.

        Can be initialized either with an Inf2Vec model or by providing embedding
        matrices directly.

        Args:
            graph: IMGraph graph object.
            inf2vec_model: Trained Inf2Vec model. If provided, embeddings are extracted from it.
            source_embeddings: Source embedding matrix with shape (num_nodes, dim).
                               Ignored if inf2vec_model is provided.
            target_embeddings: Target embedding matrix with shape (num_nodes, dim).
                               Ignored if inf2vec_model is provided.
            diffusion_model: Name of the diffusion model, supports 'IC' or 'LT', defaults to None.

        Raises:
            ValueError: No embedding data was provided.
        """
        super().__init__(graph, diffusion_model)

        if inf2vec_model is not None:
            if inf2vec_model.source_embeddings is None:
                raise ValueError("The Inf2Vec model has not been trained yet; please call the train() method first.")
            source = inf2vec_model.source_embeddings
            target = inf2vec_model.target_embeddings
        elif source_embeddings is not None and target_embeddings is not None:
            source = source_embeddings
            target = target_embeddings
        else:
            raise ValueError(
                "Either inf2vec_model or source_embeddings/target_embeddings must be provided."
            )

        source = np.asarray(source, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if source.ndim != 2 or target.ndim != 2:
            raise ValueError("source_embeddings and target_embeddings must be 2D matrices")
        if source.shape[0] != graph.num_nodes or target.shape[0] != graph.num_nodes:
            raise ValueError(
                f"Embedding matrix node count must match graph node count: graph={graph.num_nodes}, "
                f"source={source.shape[0]}, target={target.shape[0]}"
            )
        if source.shape[1] != target.shape[1]:
            raise ValueError(
                f"source and target embedding dimensions must match: {source.shape[1]} != {target.shape[1]}"
            )
        if not (np.all(np.isfinite(source)) and np.all(np.isfinite(target))):
            raise ValueError("Embedding matrices must not contain NaN or Inf")
        self.source_embeddings = source
        self.target_embeddings = target

        self._influence_matrix: Optional[np.ndarray] = None

    def _compute_influence_matrix(self) -> np.ndarray:
        """Compute the influence probability matrix D = softmax(S · T^T).

        Returns:
            np.ndarray: Influence probability matrix with shape (num_nodes, num_nodes).
        """
        D = np.dot(self.source_embeddings, self.target_embeddings.T)
        if D.size == 0:
            return np.zeros((0, 0), dtype=np.float64)

        D = D - np.max(D, axis=1, keepdims=True)
        exp_D = np.exp(D)
        row_sum = np.sum(exp_D, axis=1, keepdims=True)
        D = np.divide(exp_D, row_sum, out=np.zeros_like(exp_D), where=row_sum > 0)

        return D

    def _compute_budgets(self, top_p: float = 100.0) -> tuple:
        """Compute the budget (number of influenced nodes) for each candidate node.

        Budgets are allocated proportionally based on the L2 norm of the Source embedding.

        Args:
            top_p: Select the top top_p% of nodes by Source norm as candidate seeds.

        Returns:
            tuple: (chosen_indices, budgets) Candidate node indices and their corresponding budgets.
        """
        norms = np.linalg.norm(self.source_embeddings, axis=1)

        num_nodes = self.graph.num_nodes
        if num_nodes == 0:
            return np.array([], dtype=int), np.array([], dtype=int)
        top_p = max(0.0, min(100.0, float(top_p)))
        num_candidates = max(1, int(top_p * num_nodes / 100.0))
        num_candidates = min(num_candidates, num_nodes)
        chosen = np.argsort(-norms)[:num_candidates]

        chosen_norms = norms[chosen]
        total_norm = np.sum(chosen_norms)

        if total_norm == 0:
            budgets = np.ones(len(chosen), dtype=np.float64)
        else:
            budgets = num_nodes * chosen_norms / total_norm

        budgets = np.rint(budgets).astype(int)
        budgets = np.maximum(budgets, 1)

        return chosen, budgets

    def run(self, k: int, top_p: float = 100.0) -> Set[int]:
        """Run the IMInfector algorithm to select seed nodes.

        Based on the influence probability matrix D, selects seeds using a
        CELF-like greedy strategy. The budget (number of influenced nodes) of each
        seed is determined by the L2 norm of its Source embedding.

        Args:
            k: Number of seeds.
            top_p: Select the top top_p% of nodes by Source norm as candidate seeds. Defaults to 100.0.

        Returns:
            Set[int]: Set of selected seed nodes.
        """
        num_nodes = self.graph.num_nodes
        if k <= 0 or num_nodes <= 0:
            self.seeds = []
            return set()
        k = min(k, num_nodes)

        D = self._compute_influence_matrix()
        chosen, budgets = self._compute_budgets(top_p)
        if len(chosen) == 0:
            self.seeds = []
            return set()
        budget_map = {int(cand): int(budget) for cand, budget in zip(chosen, budgets)}

        num_targets = D.shape[1]
        influenced = np.zeros(num_targets, dtype=bool)
        total_set = set(range(num_targets))
        seeds = []

        Q = []
        for i, cand in enumerate(chosen):
            budget = int(budgets[i])
            uninfected = list(total_set - set(np.where(influenced)[0]))
            if len(uninfected) > 0 and budget <= len(uninfected):
                top_indices = np.argpartition(D[cand, uninfected], -budget)[-budget:]
                spread = sum(D[cand, uninfected][top_indices])
            elif len(uninfected) > 0:
                spread = sum(D[cand, uninfected])
            else:
                spread = 0.0
            Q.append([int(cand), float(spread), 0])

        Q.sort(key=lambda x: x[1], reverse=True)

        while len(seeds) < k and len(Q) > 0:
            u = Q[0]
            cand = u[0]
            budget = budget_map[int(cand)]
            uninfected = list(total_set - set(np.where(influenced)[0]))

            if u[2] == len(seeds):
                if len(uninfected) > 0 and budget > 0:
                    actual_budget = min(budget, len(uninfected))
                    top_indices = np.argpartition(D[cand, uninfected], -actual_budget)[-actual_budget:]
                    influenced_nodes = np.array(uninfected)[top_indices]
                    influenced[influenced_nodes] = 1

                seeds.append(cand)
                Q = [item for item in Q if item[0] != cand]
            else:
                if len(uninfected) > 0 and budget > 0:
                    actual_budget = min(budget, len(uninfected))
                    top_indices = np.argpartition(D[cand, uninfected], -actual_budget)[-actual_budget:]
                    spread = sum(D[cand, uninfected][top_indices])
                else:
                    spread = 0.0

                u[1] = spread
                u[2] = len(seeds)
                Q = sorted(Q, key=lambda x: x[1], reverse=True)

        self.seeds = seeds
        return set(seeds)

    def get_influence_matrix(self) -> np.ndarray:
        """Get the influence probability matrix.

        Returns:
            np.ndarray: Influence probability matrix with shape (num_nodes, num_nodes).
        """
        if self._influence_matrix is None:
            self._influence_matrix = self._compute_influence_matrix()
        return self._influence_matrix

    def get_influence_probability(self, source: int, target: int) -> float:
        """Compute the influence probability of node source on node target.

        Args:
            source: Source node ID.
            target: Target node ID.

        Returns:
            float: Influence probability.
        """
        D = self.get_influence_matrix()
        return float(np.clip(D[source, target], 0.0, 1.0))

    def get_influence_weights(self) -> Dict[tuple, float]:
        """Compute the influence weight of all edges (normalized).

        Returns:
            Dict[tuple, float]: Mapping from edge to influence weight.
        """
        D = self.get_influence_matrix()
        result: Dict[tuple, float] = {}

        for u in range(self.graph.num_nodes):
            for v in self.graph.out_neighbors(u):
                result[(u, v)] = float(np.clip(D[u, v], 0.0, 1.0))

        return result
