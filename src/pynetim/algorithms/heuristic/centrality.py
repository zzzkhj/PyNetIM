"""Centrality heuristic algorithms.

Contains influence maximization algorithms based on node centrality.
"""

import heapq
from typing import List, Set, Dict, TYPE_CHECKING
from collections import defaultdict

if TYPE_CHECKING:
    from ...graph import IMGraph

from ..base_algorithm import BaseAlgorithm
from ...graph import compute_k_shell_values as _compute_k_shell_values


class DegreeCentralityAlgorithm(BaseAlgorithm):
    """Degree centrality heuristic algorithm.

    Selects the nodes with the largest out-degree as seed nodes; this is the
    simplest and fastest heuristic method.
    Suitable for use as a baseline algorithm for comparison.

    Time complexity: O(n log n)

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import DegreeCentralityAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = DegreeCentralityAlgorithm(graph)
        >>> seeds = algo.run(k=10)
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
        if k <= 0 or self.graph.num_nodes <= 0:
            self.seeds = []
            return set()
        k = min(k, self.graph.num_nodes)
        degrees = [(self.graph.out_degree(v), v) for v in range(self.graph.num_nodes)]
        degrees.sort(reverse=True)
        seeds = [v for _, v in degrees[:k]]
        self.seeds = seeds
        return set(seeds)


class PageRankAlgorithm(BaseAlgorithm):
    """PageRank heuristic algorithm.

    Based on Google's PageRank algorithm, evaluates node importance by simulating
    a random walk. A node's importance depends on the importance of the nodes
    pointing to it.

    Time complexity: O(n * max_iter)

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import PageRankAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = PageRankAlgorithm(graph)
        >>> seeds = algo.run(k=10)

    References:
        Brin, S., & Page, L. (1998). The anatomy of a large-scale hypertextual
        Web search engine. Computer networks and ISDN systems, 30(1-7), 107-117.
    """

    def __init__(self, graph: 'IMGraph', diffusion_model: str = None,
                 damping: float = 0.85, max_iter: int = 100, tol: float = 1e-6):
        """Initialize the PageRank algorithm.

        Args:
            graph: Input graph object.
            diffusion_model: Diffusion model (not used by this algorithm).
            damping: Damping factor representing the probability of continuing the random walk, defaults to 0.85.
            max_iter: Maximum number of iterations, defaults to 100.
            tol: Convergence threshold, defaults to 1e-6.
        """
        super().__init__(graph, diffusion_model)
        self.damping = damping
        self.max_iter = max_iter
        self.tol = tol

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
            self.pr = {}
            return set()
        k = min(k, n)
        pr = {v: 1.0 / n for v in range(n)}

        in_neighbors: Dict[int, List[tuple]] = defaultdict(list)
        out_weights = {}

        for v in range(n):
            neighbors = list(self.graph.out_neighbors_with_weights(v))
            total_w = sum(max(0.0, w) for _, w in neighbors)
            out_weights[v] = total_w
            if total_w > 0:
                for u, w in neighbors:
                    if w > 0:
                        in_neighbors[u].append((v, w / total_w))

        for _ in range(self.max_iter):
            new_pr = {}
            diff = 0.0
            dangling_sum = sum(pr[v] for v in range(n) if out_weights[v] <= 0)
            dangling_contrib = self.damping * dangling_sum / n

            for v in range(n):
                rank_sum = dangling_contrib
                for u, normalized_w in in_neighbors[v]:
                    rank_sum += self.damping * pr[u] * normalized_w

                new_pr[v] = (1 - self.damping) / n + rank_sum
                diff += abs(new_pr[v] - pr[v])

            pr = new_pr
            if diff < self.tol:
                break

        self.pr = pr
        ranked = sorted(pr.items(), key=lambda x: x[1], reverse=True)
        seeds = [v for v, _ in ranked[:k]]
        self.seeds = seeds
        return set(seeds)


class KShellDecompositionAlgorithm(BaseAlgorithm):
    """K-shell decomposition heuristic algorithm.

    Layers the network by iteratively removing the nodes with the smallest degree.
    Nodes in the core layer (high k-shell value) are considered to have greater
    influence.

    Time complexity: O(m), where m is the number of edges

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import KShellDecompositionAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = KShellDecompositionAlgorithm(graph)
        >>> seeds = algo.run(k=10)

    References:
        Kitsak, M., Gallos, L. K., Havlin, S., Liljeros, F., Muchnik, L.,
        Stanley, H. E., & Makse, H. A. (2010). Identification of influential
        spreaders in complex networks. Nature physics, 6(11), 888-893.
    """

    def __init__(self, graph: 'IMGraph', diffusion_model: str = None):
        super().__init__(graph, diffusion_model)

    @staticmethod
    def compute_k_shell_values(graph: 'IMGraph') -> Dict[int, int]:
        """Compute the K-shell value of every node in the graph.

        Uses the Batagelj-Zaversnik algorithm with time complexity O(m).

        Args:
            graph: IMGraph graph object.

        Returns:
            Dict[int, int]: Mapping from node to K-shell value.

        Note:
            This method is a convenience wrapper around pynetim.graph.compute_k_shell_values.

        Example:
            >>> from pynetim import IMGraph
            >>> from pynetim.algorithms import KShellDecompositionAlgorithm
            >>> graph = IMGraph(edges, directed=True)
            >>> k_shell = KShellDecompositionAlgorithm.compute_k_shell_values(graph)

        References:
            Batagelj, V., & Zaversnik, M. (2003). An O(m) algorithm for
            cores decomposition of networks. arXiv preprint cs/0310049.
        """
        return _compute_k_shell_values(graph)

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

        k_shell = self.compute_k_shell_values(self.graph)
        degree = {v: self.graph.out_degree(v) for v in range(n)}

        ranked = sorted(k_shell.items(), key=lambda x: (x[1], degree[x[0]]), reverse=True)
        seeds = [v for v, _ in ranked[:k]]
        self.seeds = seeds
        return set(seeds)


class BetweennessCentralityAlgorithm(BaseAlgorithm):
    """Betweenness centrality heuristic algorithm.

    Selects nodes that act as "bridges" on shortest paths in the network. Nodes
    with high betweenness centrality control the flow of information in the
    network and are key spreading nodes.

    Time complexity: O(n * m) or O(n^2) for sparse graphs

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import BetweennessCentralityAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = BetweennessCentralityAlgorithm(graph)
        >>> seeds = algo.run(k=10)

    References:
        Freeman, L. C. (1977). A set of measures of centrality based on
        betweenness. Sociometry, 35-41.
    """

    def __init__(self, graph: 'IMGraph', diffusion_model: str = None,
                 normalized: bool = True, sample_size: int = None,
                 random_seed: int = None):
        """Initialize the betweenness centrality algorithm.

        Args:
            graph: Input graph object.
            diffusion_model: Diffusion model (not used by this algorithm).
            normalized: Whether to normalize betweenness values, defaults to True.
            sample_size: Number of sampled nodes used to speed up large-scale graph computation, defaults to None (use all nodes).
            random_seed: Random seed for sampling, defaults to None.
        """
        super().__init__(graph, diffusion_model)
        if sample_size is not None and (
            isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0
        ):
            raise ValueError("sample_size must be a positive integer or None")
        self.normalized = normalized
        self.sample_size = sample_size
        self.random_seed = random_seed

    def run(self, k: int) -> Set[int]:
        """Run the algorithm and select the k seed nodes with the greatest influence.

        Args:
            k: Number of seed nodes.

        Returns:
            Set[int]: Set of selected seed nodes.
        """
        import random
        from collections import deque

        n = self.graph.num_nodes
        if k <= 0 or n <= 0:
            self.seeds = []
            return set()
        k = min(k, n)
        betweenness = {v: 0.0 for v in range(n)}

        nodes = list(range(n))
        if self.sample_size is not None and self.sample_size < n:
            rng = random.Random(self.random_seed) if self.random_seed is not None else random.Random()
            nodes = rng.sample(nodes, self.sample_size)

        adj = {}
        for v in range(n):
            adj[v] = [u for u, _ in self.graph.out_neighbors_with_weights(v)]

        for s in nodes:
            stack = []
            predecessors = {v: [] for v in range(n)}
            sigma = {v: 0 for v in range(n)}
            sigma[s] = 1
            dist = {v: -1 for v in range(n)}
            dist[s] = 0

            queue = deque([s])

            while queue:
                v = queue.popleft()
                stack.append(v)

                for w in adj[v]:
                    if dist[w] < 0:
                        queue.append(w)
                        dist[w] = dist[v] + 1

                    if dist[w] == dist[v] + 1:
                        sigma[w] += sigma[v]
                        predecessors[w].append(v)

            delta = {v: 0.0 for v in range(n)}

            while stack:
                w = stack.pop()
                for v in predecessors[w]:
                    delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w])

                if w != s:
                    betweenness[w] += delta[w]

        if self.normalized and n > 2:
            scale = 1.0 / ((n - 1) * (n - 2))
            for v in betweenness:
                betweenness[v] *= scale

        ranked = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)
        seeds = [v for v, _ in ranked[:k]]
        self.seeds = seeds
        return set(seeds)


class ClosenessCentralityAlgorithm(BaseAlgorithm):
    """Closeness centrality heuristic algorithm.

    Selects nodes that are closest to other nodes in the network. Nodes with high
    closeness centrality can quickly spread information across the entire network.

    Time complexity: O(n * m)

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import ClosenessCentralityAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = ClosenessCentralityAlgorithm(graph)
        >>> seeds = algo.run(k=10)

    References:
        Sabidussi, G. (1966). The centrality index of a graph.
        Psychometrika, 31(4), 581-603.
    """

    def __init__(self, graph: 'IMGraph', diffusion_model: str = None):
        super().__init__(graph, diffusion_model)

    def _bfs_distances(self, source: int, adj: Dict[int, List[int]] = None) -> Dict[int, int]:
        from collections import deque

        n = self.graph.num_nodes
        dist = {v: -1 for v in range(n)}
        dist[source] = 0
        queue = deque([source])

        if adj is None:
            adj = {}
            for v in range(n):
                adj[v] = [u for u, _ in self.graph.out_neighbors_with_weights(v)]

        while queue:
            v = queue.popleft()
            for w in adj[v]:
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    queue.append(w)

        return dist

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
            self.closeness = {}
            return set()
        k = min(k, n)
        closeness = {}
        adj = {
            v: [u for u, _ in self.graph.out_neighbors_with_weights(v)]
            for v in range(n)
        }

        for v in range(n):
            dist = self._bfs_distances(v, adj)
            reachable = sum(1 for d in dist.values() if d > 0)
            total_dist = sum(d for d in dist.values() if d > 0)

            if total_dist > 0 and n > 1:
                # Compute average distance only over reachable nodes, scaled by the reachable node ratio
                closeness[v] = (reachable / total_dist) * (reachable / (n - 1))
            else:
                closeness[v] = 0.0

        self.closeness = closeness
        ranked = sorted(closeness.items(), key=lambda x: x[1], reverse=True)
        seeds = [v for v, _ in ranked[:k]]
        self.seeds = seeds
        return set(seeds)


class EigenvectorCentralityAlgorithm(BaseAlgorithm):
    """Eigenvector centrality heuristic algorithm.

    A node's importance depends on the importance of its neighbors. If a node is
    connected to many important nodes, then it is also more important itself.

    Time complexity: O(n * max_iter)

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import EigenvectorCentralityAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = EigenvectorCentralityAlgorithm(graph)
        >>> seeds = algo.run(k=10)

    References:
        Bonacich, P. (1972). Factoring and weighting approaches to status
        scores and clique identification. Journal of Mathematical Sociology,
        2(1), 113-120.
    """

    def __init__(self, graph: 'IMGraph', diffusion_model: str = None,
                 max_iter: int = 100, tol: float = 1e-6):
        """Initialize the eigenvector centrality algorithm.

        Args:
            graph: Input graph object.
            diffusion_model: Diffusion model (not used by this algorithm).
            max_iter: Maximum number of iterations, defaults to 100.
            tol: Convergence threshold, defaults to 1e-6.
        """
        super().__init__(graph, diffusion_model)
        self.max_iter = max_iter
        self.tol = tol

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

        adj = {}
        for v in range(n):
            adj[v] = list(self.graph.in_neighbors(v))

        x = {v: 1.0 for v in range(n)}

        for _ in range(self.max_iter):
            x_new = {}
            for v in range(n):
                x_new[v] = sum(x[u] for u in adj[v])

            norm = max(abs(v) for v in x_new.values())
            if norm > 0:
                for v in x_new:
                    x_new[v] /= norm

            diff = sum(abs(x_new[v] - x[v]) for v in range(n))
            x = x_new

            if diff < self.tol:
                break

        ranked = sorted(x.items(), key=lambda item: item[1], reverse=True)
        seeds = [v for v, _ in ranked[:k]]
        self.seeds = seeds
        return set(seeds)
