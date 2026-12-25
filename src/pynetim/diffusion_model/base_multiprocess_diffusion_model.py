"""Base class for multiprocess custom diffusion models."""

import random
import sys
import multiprocessing as mp
from typing import Set, List, Tuple, TYPE_CHECKING
from abc import ABC, abstractmethod

if TYPE_CHECKING:
    from ..graph import IMGraph

_global_graph = None
_global_model_class = None


def _init_worker(graph_data, model_class):
    """Initialize a worker process.

    Args:
        graph_data: Graph data dictionary containing edges, weights, directed, and num_nodes.
        model_class: Model class.
    """
    global _global_graph, _global_model_class
    from ..graph import IMGraph
    _global_graph = IMGraph(
        graph_data['edges'],
        graph_data['weights'],
        graph_data['directed'],
        graph_data.get('renumber', False),
        graph_data.get('num_nodes'),
    )
    _global_model_class = model_class


def _run_trial_worker(args):
    """Worker function that runs a single trial.

    Args:
        args: Tuple containing (seeds, random_seed).

    Returns:
        Tuple: Result tuple of a single trial.
    """
    seeds, random_seed = args
    model = _global_model_class(_global_graph, seeds)
    return model.run_single_trial(list(seeds), random_seed)


class BaseMultiprocessDiffusionModel(ABC):
    """Base class for multiprocess custom diffusion models.

    A pure Python implementation that uses multiprocessing for true parallel
    computation. Not limited by the Python GIL, so multiple processes can
    genuinely speed up execution. Suitable for large-scale simulations and
    custom models that need parallel acceleration.

    Attributes:
        graph: Graph object.
        seeds: Set of seed nodes.
        num_nodes: Number of nodes.

    Example:
        >>> from pynetim.diffusion_model import BaseMultiprocessDiffusionModel
        >>>
        >>> class MyICModel(BaseMultiprocessDiffusionModel):
        ...     def run_single_trial(self, seeds, random_seed):
        ...         import random
        ...         random.seed(random_seed)
        ...         activated = set(seeds)
        ...         current = list(seeds)
        ...         count = len(seeds)
        ...         frequency = [0] * self.graph.num_nodes
        ...
        ...         while current:
        ...             new_active = []
        ...             for node in current:
        ...                 for neighbor, weight in self.graph.out_neighbors_with_weights(node):
        ...                     if neighbor not in activated and random.random() < weight:
        ...                         activated.add(neighbor)
        ...                         new_active.append(neighbor)
        ...                         count += 1
        ...                         frequency[neighbor] += 1
        ...             current = new_active
        ...
        ...         return count, activated, frequency
        ...
        >>> model = MyICModel(graph, {0, 1})
        >>> avg = model.run_monte_carlo_diffusion(mc_rounds=1000, num_processes=4, random_seed=42)
    """

    def __init__(self, graph: 'IMGraph', seeds: Set[int]):
        """Initialize the diffusion model.

        Args:
            graph: Graph object.
            seeds: Set of seed nodes.
        """
        self.graph = graph
        self.num_nodes = graph.num_nodes
        self.seeds = set(self._validate_seeds(seeds))

    def _validate_seeds(self, seeds: Set[int]) -> Set[int]:
        validated = set(seeds)
        for seed in validated:
            if not isinstance(seed, int) or seed < 0 or seed >= self.num_nodes:
                raise ValueError(
                    f"Seed node {seed!r} is out of range [0, {self.num_nodes})"
                )
        return validated

    def set_seeds(self, seeds: Set[int]):
        """Set the seed node set.

        Args:
            seeds: New set of seed nodes.
        """
        self.seeds = self._validate_seeds(seeds)

    @abstractmethod
    def run_single_trial(self, seeds: List[int], random_seed: int) -> Tuple[int, Set[int], List[int]]:
        """Run a single diffusion trial.

        Subclasses must override this method to implement custom diffusion logic.

        Args:
            seeds: List of initial seed nodes.
            random_seed: Random seed used to make results reproducible.

        Returns:
            Tuple[int, Set[int], List[int]]: A three-element tuple:
                - Total number of activated nodes
                - Set of activated nodes
                - Activation frequency list for each node
        """
        raise NotImplementedError

    def _get_graph_data(self) -> dict:
        """Get graph data for inter-process transfer.

        Returns:
            dict: Dictionary containing edges, weights, and directed.
        """
        sparse_matrix = self.graph.get_adj_matrix_sparse()
        edges = [(u, v) for u, v, _ in sparse_matrix]
        weights = [w for _, _, w in sparse_matrix]
        return {
            'edges': edges,
            'weights': weights,
            'directed': self.graph.directed,
            'num_nodes': self.graph.num_nodes,
            'renumber': False,
        }

    def run_monte_carlo_diffusion(
        self,
        mc_rounds: int,
        num_processes: int = None,
        show_progress: bool = False,
        random_seed: int = None,
        normalize: bool = False
    ) -> float:
        """Run Monte Carlo simulation and compute average influence.

        Args:
            mc_rounds: Number of Monte Carlo rounds; 1000-10000 is recommended.
            num_processes: Number of processes. Defaults to the number of CPU cores.
            show_progress: Whether to show a progress bar (not implemented yet).
            random_seed: Random seed. Defaults to None (different results each run).
            normalize: Whether to normalize the result (divide by the number of nodes). Defaults to False.

        Returns:
            float: Average number of activated nodes. If normalize=True, returns the normalized influence ratio.

        Note:
            When the number of rounds is large (>= num_processes * 10), multiprocess parallelism is enabled automatically.
        """
        if mc_rounds <= 0:
            raise ValueError("mc_rounds must be greater than 0")
        if num_processes is None:
            num_processes = mp.cpu_count()
        if num_processes <= 0:
            raise ValueError("num_processes must be greater than 0")

        if random_seed is None:
            base_seed = random.randint(0, 2**31 - 1)
        else:
            if not isinstance(random_seed, int) or random_seed < 0:
                raise ValueError("random_seed must be a non-negative integer or None")
            base_seed = random_seed
        rng_seeds = [base_seed + i for i in range(mc_rounds)]

        if num_processes > 1 and mc_rounds >= num_processes * 10:
            graph_data = self._get_graph_data()
            args_list = [(self.seeds, rng_seeds[i]) for i in range(mc_rounds)]

            ctx = mp.get_context('fork' if sys.platform != 'win32' else 'spawn')
            with ctx.Pool(
                processes=num_processes,
                initializer=_init_worker,
                initargs=(graph_data, self.__class__)
            ) as pool:
                results = pool.map(_run_trial_worker, args_list)

            total_activated = sum(r[0] for r in results)
        else:
            total_activated = 0
            for i in range(mc_rounds):
                count, _, _ = self.run_single_trial(list(self.seeds), rng_seeds[i])
                total_activated += count

        avg = total_activated / mc_rounds
        return avg / self.num_nodes if normalize and self.num_nodes > 0 else avg

    def run_monte_carlo_with_frequency(
        self,
        mc_rounds: int,
        num_processes: int = None,
        random_seed: int = None,
        normalize: bool = False
    ) -> Tuple[float, List[int]]:
        """Run Monte Carlo simulation and return average influence and activation frequencies.

        Args:
            mc_rounds: Number of Monte Carlo rounds; 1000-10000 is recommended.
            num_processes: Number of processes. Defaults to the number of CPU cores.
            random_seed: Random seed. Defaults to None (different results each run).
            normalize: Whether to normalize the result (divide by the number of nodes). Defaults to False.

        Returns:
            Tuple[float, List[int]]: A two-element tuple:
                - Average number of activated nodes. If normalize=True, returns the normalized influence ratio.
                - Activation frequency list for each node
        """
        if mc_rounds <= 0:
            raise ValueError("mc_rounds must be greater than 0")
        if num_processes is None:
            num_processes = mp.cpu_count()
        if num_processes <= 0:
            raise ValueError("num_processes must be greater than 0")

        if random_seed is None:
            base_seed = random.randint(0, 2**31 - 1)
        else:
            if not isinstance(random_seed, int) or random_seed < 0:
                raise ValueError("random_seed must be a non-negative integer or None")
            base_seed = random_seed
        rng_seeds = [base_seed + i for i in range(mc_rounds)]

        if num_processes > 1 and mc_rounds >= num_processes * 10:
            graph_data = self._get_graph_data()
            args_list = [(self.seeds, rng_seeds[i]) for i in range(mc_rounds)]

            ctx = mp.get_context('fork' if sys.platform != 'win32' else 'spawn')
            with ctx.Pool(
                processes=num_processes,
                initializer=_init_worker,
                initargs=(graph_data, self.__class__)
            ) as pool:
                results = pool.map(_run_trial_worker, args_list)

            total_activated = sum(r[0] for r in results)
            total_frequency = [0] * self.num_nodes
            for _, _, freq in results:
                for i, f in enumerate(freq):
                    total_frequency[i] += f
        else:
            total_activated = 0
            total_frequency = [0] * self.num_nodes
            for i in range(mc_rounds):
                count, _, freq = self.run_single_trial(list(self.seeds), rng_seeds[i])
                total_activated += count
                for j, f in enumerate(freq):
                    total_frequency[j] += f

        avg = total_activated / mc_rounds
        return (avg / self.num_nodes if normalize and self.num_nodes > 0 else avg), total_frequency
