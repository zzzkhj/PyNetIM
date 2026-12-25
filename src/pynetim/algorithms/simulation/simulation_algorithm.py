"""Monte Carlo simulation-based greedy influence maximization algorithms."""

import heapq
from typing import List, Set, TYPE_CHECKING

from tqdm import tqdm

if TYPE_CHECKING:
    from ...graph import IMGraph
    from ...diffusion_model import IndependentCascadeModel, LinearThresholdModel

from ..base_algorithm import BaseAlgorithm


class GreedyAlgorithm(BaseAlgorithm):
    """Greedy algorithm.

    Iteratively selects the node with the greatest marginal influence as a seed
    node until k seed nodes have been selected. Each selection requires computing
    the marginal gain of all candidate nodes.

    This algorithm has high accuracy but is slow, suitable for small-scale graphs
    or scenarios requiring high precision.

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.
        diffusion_model: Diffusion model class.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import GreedyAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = GreedyAlgorithm(graph, diffusion_model='IC')
        >>> seeds = algo.run(k=10, mc_rounds=1000, use_multithread=True, num_threads=4)

    References:
        Kempe, D., Kleinberg, J., & Tardos, É. (2003). Maximizing the spread
        of influence through a social network. KDD, 137-146.
    """

    def __init__(self, graph: 'IMGraph', diffusion_model: str = 'IC'):
        """Initialize the greedy algorithm.

        Args:
            graph: Input graph object.
            diffusion_model: Name of the diffusion model, supports 'IC' or 'LT', defaults to 'IC'.
        """
        super().__init__(graph, diffusion_model)

    def run(self, k: int, mc_rounds: int = 1000, use_multithread: bool = False,
            num_threads: int = 4, show_progress: bool = True, random_seed: int = None) -> Set[int]:
        """Run the greedy algorithm to select seed nodes.

        Args:
            k: Number of seed nodes to select.
            mc_rounds: Number of Monte Carlo simulation rounds, defaults to 1000.
            use_multithread: Whether to enable multithreading, defaults to False.
            num_threads: Number of threads, defaults to 4. Must be greater than 0 when use_multithread=True.
            show_progress: Whether to show the progress bar, defaults to True.
            random_seed: Random seed, defaults to None (different result each time).

        Returns:
            Set[int]: Set of selected seed nodes.

        Raises:
            ValueError: Raised when use_multithread=True but num_threads <= 0.

        Note:
            Time complexity is O(k * n * mc_rounds), where n is the number of nodes.
            For large-scale graphs, CELFAlgorithm or IMMAlgorithm is recommended.
        """
        if mc_rounds <= 0:
            raise ValueError("mc_rounds must be greater than 0")
        if num_threads <= 0:
            raise ValueError("Number of threads (num_threads) must be greater than 0")
        if k <= 0 or self.graph.num_nodes <= 0:
            self.seeds = []
            return set()

        k = min(k, self.graph.num_nodes)
        seeds_set: Set[int] = set()
        seeds_list: List[int] = []
        nodes = set(range(self.graph.num_nodes))

        outer_pbar = tqdm(range(k), desc="Selecting seed nodes", disable=not show_progress)

        for i in outer_pbar:
            best_node = None
            best_gain = -1.0

            node_list = list(nodes - seeds_set)
            if not node_list:
                break
            inner_pbar = tqdm(node_list, desc=f"Evaluating candidate nodes ({i+1}/{k})",
                             leave=False, disable=not show_progress)

            model_without = self.diffusion_model(self.graph, seeds_set)
            avg_without = model_without.run_monte_carlo_diffusion(
                mc_rounds, random_seed, use_multithread, num_threads)

            for node in inner_pbar:
                model_with = self.diffusion_model(self.graph, seeds_set | {node})
                avg_with = model_with.run_monte_carlo_diffusion(
                    mc_rounds, random_seed, use_multithread, num_threads)

                marginal_gain = avg_with - avg_without

                if marginal_gain > best_gain:
                    best_gain = marginal_gain
                    best_node = node

                if show_progress:
                    inner_pbar.set_postfix({'Current best gain': f'{best_gain:.4f}'})

            if best_node is None:
                break
            seeds_set.add(best_node)
            seeds_list.append(best_node)
            if show_progress:
                outer_pbar.set_description(f"Selected node: {best_node}")

        self.seeds = seeds_list
        return set(seeds_list)


class CELFPlusAlgorithm(BaseAlgorithm):
    """CELF++ algorithm.

    CELF++ is an improved version of the CELF algorithm that further exploits
    submodularity to reduce computation. When updating a node's marginal gain, it
    also considers the current best candidate node; if that node's gain is still
    the largest, it is selected directly, avoiding extra recomputation.

    This algorithm has high accuracy and is faster than CELF, suitable for
    medium-scale graphs.

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.
        diffusion_model: Diffusion model class.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import CELFPlusAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = CELFPlusAlgorithm(graph, diffusion_model='IC')
        >>> seeds = algo.run(k=10, mc_rounds=1000, use_multithread=True, num_threads=4)

    References:
        Goyal, A., Lu, W., & Lakshmanan, L. V. (2011).
        CELF++: Optimizing the greedy algorithm for influence maximization
        in social networks. WWW, 47-48.
    """

    def __init__(self, graph: 'IMGraph', diffusion_model: str = 'IC'):
        """Initialize the CELF++ algorithm.

        Args:
            graph: Input graph object.
            diffusion_model: Name of the diffusion model, supports 'IC' or 'LT', defaults to 'IC'.
        """
        super().__init__(graph, diffusion_model)

    def run(self, k: int, mc_rounds: int = 1000, use_multithread: bool = False,
            num_threads: int = 4, show_progress: bool = True, random_seed: int = None) -> Set[int]:
        """Run the CELF++ algorithm to select seed nodes.

        Args:
            k: Number of seed nodes to select.
            mc_rounds: Number of Monte Carlo simulation rounds, defaults to 1000.
            use_multithread: Whether to enable multithreading, defaults to False.
            num_threads: Number of threads, defaults to 4. Must be greater than 0 when use_multithread=True.
            show_progress: Whether to show the progress bar, defaults to True.
            random_seed: Random seed, defaults to None (different result each time).

        Returns:
            Set[int]: Set of selected seed nodes.

        Raises:
            ValueError: Raised when use_multithread=True but num_threads <= 0.

        Note:
            CELF++ is faster than CELF while guaranteeing the same approximation ratio.
        """
        if mc_rounds <= 0:
            raise ValueError("mc_rounds must be greater than 0")
        if num_threads <= 0:
            raise ValueError("Number of threads (num_threads) must be greater than 0")
        if k <= 0 or self.graph.num_nodes <= 0:
            self.seeds = []
            return set()

        k = min(k, self.graph.num_nodes)
        seeds_set: Set[int] = set()
        seeds_list: List[int] = []
        node_list = list(range(self.graph.num_nodes))

        def evaluate(seed_set: Set[int]) -> float:
            """Estimate the expected influence of a given seed set using the diffusion model."""
            model = self.diffusion_model(self.graph, seed_set)
            return model.run_monte_carlo_diffusion(
                mc_rounds, random_seed, use_multithread, num_threads)

        # Initialize mg1(v) = σ({v}) and mg2(v) = σ({v, prev_best}) - σ({prev_best})
        init_pbar = tqdm(node_list, desc="Initializing marginal gains", disable=not show_progress)
        mg1 = {}
        for node in init_pbar:
            mg1[node] = evaluate({node})

        prev_best = max(node_list, key=lambda v: mg1[v])
        prev_best_avg = evaluate({prev_best})

        heap = []
        for node in node_list:
            if node == prev_best:
                mg2_val = 0.0
            else:
                mg2_val = evaluate({prev_best, node}) - prev_best_avg
            heapq.heappush(heap, (-mg1[node], node, 0, prev_best, mg2_val))

        last_selected = None
        main_pbar = tqdm(range(k), desc="Selecting seed nodes", disable=not show_progress)

        for _ in main_pbar:
            selected = None
            while heap:
                neg_gain, node, last_s_size, last_prev, mg2_val = heapq.heappop(heap)

                if last_s_size == len(seeds_set):
                    selected = node
                    break

                if (last_s_size == len(seeds_set) - 1
                        and last_prev == last_selected
                        and mg2_val is not None):
                    # CELF++ fast path: the prev_best from the last mg2 computation has already been added to the current S
                    heapq.heappush(heap, (-mg2_val, node, len(seeds_set), None, None))
                    continue

                base_avg = evaluate(seeds_set)
                new_mg1 = evaluate(seeds_set | {node}) - base_avg
                new_mg2 = None
                if prev_best is not None and prev_best != node and prev_best not in seeds_set:
                    with_prev = evaluate(seeds_set | {prev_best})
                    new_mg2 = evaluate(seeds_set | {prev_best, node}) - with_prev
                heapq.heappush(
                    heap,
                    (-new_mg1, node, len(seeds_set), prev_best, new_mg2),
                )

            if selected is None:
                break
            seeds_set.add(selected)
            seeds_list.append(selected)
            last_selected = selected
            prev_best = selected
            if show_progress:
                main_pbar.set_description(f"Selected node: {selected}")

        self.seeds = seeds_list
        return set(seeds_list)


class CELFAlgorithm(BaseAlgorithm):
    """CELF algorithm.

    CELF (Cost-Effective Lazy Forward) is an optimized version of the greedy
    algorithm. It exploits the submodularity of marginal gains to reduce
    computation, maintaining node marginal gains in a priority queue to avoid
    recomputing outdated marginal gains.

    This algorithm has high accuracy and is 2-7 times faster than the greedy
    algorithm, suitable for medium-scale graphs.

    Attributes:
        graph: Input graph object.
        seeds: Set of seed nodes.
        diffusion_model: Diffusion model class.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import CELFAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = CELFAlgorithm(graph, diffusion_model='IC')
        >>> seeds = algo.run(k=10, mc_rounds=1000, use_multithread=True, num_threads=4)

    References:
        Leskovec, J., Krause, A., Guestrin, C., Faloutsos, C., VanBriesen, J.,
        & Glance, N. (2007). Cost-effective outbreak detection in networks.
        KDD, 420-429.
    """

    def __init__(self, graph: 'IMGraph', diffusion_model: str = 'IC'):
        """Initialize the CELF algorithm.

        Args:
            graph: Input graph object.
            diffusion_model: Name of the diffusion model, supports 'IC' or 'LT', defaults to 'IC'.
        """
        super().__init__(graph, diffusion_model)

    def run(self, k: int, mc_rounds: int = 1000, use_multithread: bool = False,
            num_threads: int = 4, show_progress: bool = True, random_seed: int = None) -> Set[int]:
        """Run the CELF algorithm to select seed nodes.

        Args:
            k: Number of seed nodes to select.
            mc_rounds: Number of Monte Carlo simulation rounds, defaults to 1000.
            use_multithread: Whether to enable multithreading, defaults to False.
            num_threads: Number of threads, defaults to 4. Must be greater than 0 when use_multithread=True.
            show_progress: Whether to show the progress bar, defaults to True.
            random_seed: Random seed, defaults to None (different result each time).

        Returns:
            Set[int]: Set of selected seed nodes.

        Raises:
            ValueError: Raised when use_multithread=True but num_threads <= 0.

        Note:
            By exploiting submodularity, CELF is 2-7 times faster than the greedy algorithm while guaranteeing the same approximation ratio.
        """
        if mc_rounds <= 0:
            raise ValueError("mc_rounds must be greater than 0")
        if num_threads <= 0:
            raise ValueError("Number of threads (num_threads) must be greater than 0")
        if k <= 0 or self.graph.num_nodes <= 0:
            self.seeds = []
            return set()

        k = min(k, self.graph.num_nodes)
        seeds_set: Set[int] = set()
        seeds_list: List[int] = []
        heap = []

        node_list = list(range(self.graph.num_nodes))
        init_pbar = tqdm(node_list, desc="Initializing marginal gains", disable=not show_progress)

        for node in init_pbar:
            model = self.diffusion_model(self.graph, {node})
            mg = model.run_monte_carlo_diffusion(mc_rounds, random_seed, use_multithread, num_threads)
            heap.append((-mg, node, 0))

        heapq.heapify(heap)

        main_pbar = tqdm(range(k), desc="Selecting seed nodes", disable=not show_progress)

        for _ in main_pbar:
            if not heap:
                break
            model_without = self.diffusion_model(self.graph, seeds_set)
            avg_without = model_without.run_monte_carlo_diffusion(
                mc_rounds, random_seed, use_multithread, num_threads)

            while heap:
                neg_gain, node, last_s_size = heapq.heappop(heap)

                if last_s_size == len(seeds_set):
                    seeds_set.add(node)
                    seeds_list.append(node)
                    if show_progress:
                        main_pbar.set_description(f"Selected node: {node}")
                    break
                else:
                    model_with = self.diffusion_model(self.graph, seeds_set | {node})
                    avg_with = model_with.run_monte_carlo_diffusion(
                        mc_rounds, random_seed, use_multithread, num_threads)

                    marginal_gain = avg_with - avg_without
                    heapq.heappush(heap, (-marginal_gain, node, len(seeds_set)))

        self.seeds = seeds_list
        return set(seeds_list)
