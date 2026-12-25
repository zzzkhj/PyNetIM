"""Discount heuristic algorithms.

Contains influence maximization algorithms based on degree discounting.
"""

import heapq
from typing import List, Set, TYPE_CHECKING
from collections import defaultdict

if TYPE_CHECKING:
    from ...graph import IMGraph

from ..base_algorithm import BaseAlgorithm


class SingleDiscountAlgorithm(BaseAlgorithm):
    """Simple degree discount heuristic algorithm.

    Selects seed nodes by iteratively choosing the node with the highest degree and
    discounting the degrees of its neighbors, to avoid selecting too many
    interconnected nodes.

    This algorithm is fast and suitable for rapid seed selection on large-scale graphs.

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import SingleDiscountAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = SingleDiscountAlgorithm(graph)
        >>> seeds = algo.run(k=10)

    References:
        Chen, W., Wang, Y., & Yang, S. (2009). Efficient influence maximization
        in social networks. KDD, 199-208.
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
        d = {v: self.graph.out_degree(v) for v in range(n)}
        seeds: List[int] = []
        selected: Set[int] = set()

        heap = [(-d[v], v) for v in range(n)]
        heapq.heapify(heap)

        while len(seeds) < k and heap:
            _, u = heapq.heappop(heap)

            if u in selected:
                continue
            seeds.append(u)
            selected.add(u)

            for v, _ in self.graph.out_neighbors_with_weights(u):
                if v not in selected:
                    d[v] -= 1
                    heapq.heappush(heap, (-d[v], v))

        self.seeds = seeds
        return set(seeds)


class DegreeDiscountAlgorithm(BaseAlgorithm):
    """Degree discount heuristic algorithm.

    An improved version of SingleDiscountAlgorithm that considers influence
    relationships between neighbors and uses a more complex discount formula to
    better estimate the marginal influence of nodes.

    This algorithm is fast and effective, suitable for seed selection on large-scale graphs.

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import DegreeDiscountAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = DegreeDiscountAlgorithm(graph, diffusion_model='IC')
        >>> seeds = algo.run(k=10)

    References:
        Chen, W., Wang, Y., & Yang, S. (2009). Efficient influence maximization
        in social networks. KDD, 199-208.
    """

    def __init__(self, graph: 'IMGraph', diffusion_model: str = 'IC'):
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
        d = {v: self.graph.out_degree(v) for v in range(n)}
        dd = d.copy()
        t = defaultdict(int)
        seeds: List[int] = []

        heap = [(-dd[v], v) for v in range(n)]
        heapq.heapify(heap)
        selected: Set[int] = set()

        while len(seeds) < k and heap:
            _, u = heapq.heappop(heap)
            if u in selected:
                continue
            seeds.append(u)
            selected.add(u)

            for v, weight in self.graph.out_neighbors_with_weights(u):
                if v in selected:
                    continue
                t[v] += 1
                dd[v] = d[v] - 2 * t[v] - (d[v] - t[v]) * t[v] * weight
                heapq.heappush(heap, (-dd[v], v))

        self.seeds = seeds
        return set(seeds)
