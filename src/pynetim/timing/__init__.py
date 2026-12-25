# -*- coding: utf-8 -*-
"""Timing utilities module.

Provides multiple ways to measure algorithm runtime.
"""

from typing import List, Dict, Callable, Any, Optional, Set, TYPE_CHECKING
from functools import wraps
import time
import numpy as np

if TYPE_CHECKING:
    from ..graph import IMGraph


def measure_time(func: Callable) -> Callable:
    """Decorator: measure the runtime of a function or method.

    Works with class methods or plain functions, including C++ bound methods.

    Args:
        func: Function or method to measure.

    Returns:
        Callable: Wrapped function.

    Note:
        The decorator changes the function's return value, returning a tuple of
        (original return value, runtime).
        For class methods, the decorator handles the self argument automatically.

    Example:
        >>> from pynetim.timing import measure_time
        >>>
        >>> @measure_time
        >>> def my_algorithm(graph, k):
        ...     # Algorithm implementation
        ...     return seeds
        >>>
        >>> seeds, runtime = my_algorithm(graph, k=10)
        >>> print(f"Runtime: {runtime:.4f}s")

        Or for class methods:
        >>> class MyAlgorithm:
        ...     @measure_time
        ...     def run(self, k):
        ...         return self._find_seeds(k)
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        """Decorator wrapper returning the original result and runtime.

        Args:
            *args: Positional arguments of the original function.
            **kwargs: Keyword arguments of the original function.

        Returns:
            tuple: (original return value, runtime in seconds).
        """
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()

        runtime = end_time - start_time

        return result, runtime

    return wrapper


def measure_runtime(
    func: Callable,
    *args,
    **kwargs
) -> tuple:
    """Measure the runtime of a function.

    Args:
        func: Function to measure.
        *args: Positional arguments of the function.
        **kwargs: Keyword arguments of the function.

    Returns:
        tuple: (function return value, runtime in seconds)

    Example:
        >>> from pynetim.timing import measure_runtime
        >>> result, runtime = measure_runtime(algorithm.run, k=10)
        >>> print(f"Runtime: {runtime:.4f}s")
    """
    start_time = time.perf_counter()
    result = func(*args, **kwargs)
    end_time = time.perf_counter()

    return result, end_time - start_time


def measure_runtime_multiple_runs(
    func: Callable,
    num_runs: int = 10,
    *args,
    **kwargs
) -> Dict[str, float]:
    """Run a function multiple times and compute runtime statistics.

    Args:
        func: Function to measure.
        num_runs: Number of runs. Defaults to 10.
        *args: Positional arguments of the function.
        **kwargs: Keyword arguments of the function.

    Returns:
        Dict[str, float]: Statistics including:
            - mean: average runtime
            - std: standard deviation
            - min: minimum runtime
            - max: maximum runtime
            - median: median runtime
            - total: total runtime

    Example:
        >>> from pynetim.timing import measure_runtime_multiple_runs
        >>> stats = measure_runtime_multiple_runs(algorithm.run, num_runs=5, k=10)
        >>> print(f"Mean runtime: {stats['mean']:.4f}s")
    """
    if isinstance(num_runs, bool) or not isinstance(num_runs, int) or num_runs <= 0:
        raise ValueError(f"num_runs must be a positive integer, got: {num_runs}")

    runtimes = []

    for _ in range(num_runs):
        _, runtime = measure_runtime(func, *args, **kwargs)
        runtimes.append(runtime)

    return {
        'mean': float(np.mean(runtimes)),
        'std': float(np.std(runtimes)),
        'min': float(np.min(runtimes)),
        'max': float(np.max(runtimes)),
        'median': float(np.median(runtimes)),
        'total': float(np.sum(runtimes))
    }


class AlgorithmTimer:
    """Algorithm runtime timer.

    Measures the runtime of algorithm instances and supports multi-run statistics.

    Supported algorithm types:
        - Heuristic algorithms (DegreeDiscount, SingleDiscount, etc.): only the k argument is required
        - Greedy algorithms (Greedy, CELF): require arguments such as k, mc_rounds
        - RIS algorithms (IMM, TIM, OPIM): require k, and some require num_rr_sets

    Example:
        >>> from pynetim.timing import AlgorithmTimer
        >>> from pynetim import DegreeDiscountAlgorithm
        >>>
        >>> # Create an algorithm instance
        >>> algorithm = DegreeDiscountAlgorithm(graph)
        >>>
        >>> # Create a timer
        >>> timer = AlgorithmTimer(algorithm)
        >>>
        >>> # Single run (heuristic algorithm)
        >>> seeds, runtime = timer.run(k=10)
        >>>
        >>> # Single run (greedy algorithm)
        >>> seeds, runtime = timer.run(k=10, mc_rounds=1000, random_seed=42)
        >>>
        >>> # Multi-run statistics
        >>> stats = timer.run_multiple(k=10, num_runs=5)
        >>> print(f"Mean runtime: {stats['mean']:.4f}s")
    """

    def __init__(self, algorithm_instance):
        """Initialize the timer.

        Args:
            algorithm_instance: Algorithm instance that must have a run() method.
        """
        self.algorithm = algorithm_instance
        self._runtimes = []

    def run(self, **kwargs) -> tuple:
        """Run the algorithm and measure its runtime.

        Args:
            **kwargs: Arguments passed to the algorithm's run() method.
                     Must include k (number of seed nodes).

                     Common arguments:
                     - k: number of seed nodes (required)
                     - mc_rounds: number of Monte Carlo rounds (greedy algorithms)
                     - random_seed: random seed
                     - use_multithread: whether to enable multithreading
                     - num_rr_sets: number of RR sets (RIS algorithms)

        Returns:
            tuple: (seed node set, runtime)

        Example:
            >>> # Heuristic algorithm
            >>> seeds, runtime = timer.run(k=10)

            >>> # Greedy algorithm
            >>> seeds, runtime = timer.run(k=10, mc_rounds=1000, random_seed=42)

            >>> # OPIM algorithm
            >>> seeds, runtime = timer.run(k=10, num_rr_sets=1000)
        """
        start_time = time.perf_counter()
        result = self.algorithm.run(**kwargs)
        end_time = time.perf_counter()

        runtime = end_time - start_time
        self._runtimes.append(runtime)

        return result, runtime

    def run_multiple(self, num_runs: int = 10, **kwargs) -> Dict[str, float]:
        """Run the algorithm multiple times and compute runtime statistics.

        Args:
            num_runs: Number of runs. Defaults to 10.
            **kwargs: Arguments passed to the algorithm's run() method.
                     Must include k (number of seed nodes).

        Returns:
            Dict[str, float]: Statistics including:
                - mean: average runtime
                - std: standard deviation
                - min: minimum runtime
                - max: maximum runtime
                - median: median runtime
                - total: total runtime

        Example:
            >>> stats = timer.run_multiple(k=10, num_runs=5)
            >>> print(f"Mean: {stats['mean']:.4f}s, Std: {stats['std']:.4f}s")
        """
        if isinstance(num_runs, bool) or not isinstance(num_runs, int) or num_runs <= 0:
            raise ValueError(f"num_runs must be a positive integer, got: {num_runs}")

        runtimes = []

        for _ in range(num_runs):
            _, runtime = self.run(**kwargs)
            runtimes.append(runtime)

        return {
            'mean': float(np.mean(runtimes)),
            'std': float(np.std(runtimes)),
            'min': float(np.min(runtimes)),
            'max': float(np.max(runtimes)),
            'median': float(np.median(runtimes)),
            'total': float(np.sum(runtimes))
        }

    @property
    def last_runtime(self) -> Optional[float]:
        """Get the runtime of the most recent run.

        Returns:
            Optional[float]: Runtime in seconds, or None if the timer has never run.
        """
        return self._runtimes[-1] if self._runtimes else None

    @property
    def all_runtimes(self) -> List[float]:
        """Get all recorded runtimes.

        Returns:
            List[float]: List of runtimes.
        """
        return self._runtimes.copy()

    def clear(self):
        """Clear recorded runtimes."""
        self._runtimes.clear()


def compare_algorithms_runtime(
    algorithms: Dict[str, Any],
    **kwargs
) -> Dict[str, Dict[str, Any]]:
    """Compare the runtime of multiple algorithms.

    Args:
        algorithms: Mapping from algorithm names to algorithm instances.
        **kwargs: Arguments passed to the algorithms' run() method.
                 Must include k (number of seed nodes).

    Returns:
        Dict[str, Dict[str, Any]]: Results and runtimes for each algorithm.
            Format: {algorithm name: {'seeds': seed set, 'runtime': runtime}}

    Example:
        >>> from pynetim.timing import compare_algorithms_runtime
        >>> from pynetim import DegreeDiscountAlgorithm, CELFAlgorithm
        >>>
        >>> algorithms = {
        ...     'degree_discount': DegreeDiscountAlgorithm(graph),
        ...     'celf': CELFAlgorithm(graph)
        ... }
        >>> results = compare_algorithms_runtime(algorithms, k=10)
        >>> for name, data in results.items():
        ...     print(f"{name}: {data['runtime']:.4f}s, {len(data['seeds'])} seeds")
    """
    results = {}

    for name, algorithm in algorithms.items():
        timer = AlgorithmTimer(algorithm)
        seeds, runtime = timer.run(**kwargs)

        results[name] = {
            'seeds': seeds,
            'runtime': runtime
        }

    return results
