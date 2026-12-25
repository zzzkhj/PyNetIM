"""Voting heuristic algorithms.

Contains influence maximization algorithms based on voting mechanisms.
"""

from typing import List, Set, TYPE_CHECKING

if TYPE_CHECKING:
    from ...graph import IMGraph

from ..base_algorithm import BaseAlgorithm


class VoteRankAlgorithm(BaseAlgorithm):
    """VoteRank heuristic algorithm.

    Selects dispersed influential nodes through a voting mechanism. Each node votes
    for its neighbors; the node with the most votes is selected as a seed, and then
    the voting ability of its neighbors is weakened.
    This avoids selecting overly clustered seed nodes.

    Time complexity: O(n * k)

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import VoteRankAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = VoteRankAlgorithm(graph)
        >>> seeds = algo.run(k=10)

    References:
        Zhang, J. X., Chen, D. B., Dong, Q., & Zhao, Z. D. (2016).
        Identifying a set of influential spreaders in complex networks
        by VoteRank. Physica A: Statistical Mechanics and its Applications,
        461, 171-182.
    """

    def __init__(self, graph: 'IMGraph', diffusion_model: str = None):
        super().__init__(graph, diffusion_model)

    def run(self, k: int) -> Set[int]:
        """Run the algorithm and select the k seed nodes with the greatest influence.

        Args:
            k: Number of seed nodes.

        Returns:
            Set[int]: Set of selected seed nodes.
        """
        n = self.graph.num_nodes
        if k <= 0 or n <= 0:
            self.seeds = []
            return set()
        k = min(k, n)

        vote_ability = {v: 1.0 for v in range(n)}
        seeds: List[int] = []
        selected: Set[int] = set()

        for _ in range(k):
            votes = {v: 0.0 for v in range(n)}

            for v in range(n):
                if v in selected or vote_ability[v] <= 0:
                    continue
                for u, _ in self.graph.out_neighbors_with_weights(v):
                    votes[u] += vote_ability[v]

            candidates = [v for v in range(n) if v not in selected]
            if not candidates:
                break
            max_node = max(candidates, key=lambda v: (votes[v], -v))
            seeds.append(max_node)
            selected.add(max_node)

            # The selected node no longer participates in subsequent voting
            vote_ability[max_node] = 0.0
            degree = self.graph.out_degree(max_node)
            if degree > 0:
                for u, _ in self.graph.out_neighbors_with_weights(max_node):
                    if u not in selected:
                        vote_ability[u] = max(0.0, vote_ability[u] - 1.0 / degree)

        self.seeds = seeds
        return set(seeds)
