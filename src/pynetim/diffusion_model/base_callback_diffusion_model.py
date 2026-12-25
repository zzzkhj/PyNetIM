"""Base class for custom diffusion models that support activation callbacks."""

from typing import Set, List, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from ..graph import IMGraph

from .py_diffusion_model_base import PyDiffusionModelBase


class BaseCallbackDiffusionModel(PyDiffusionModelBase):
    """Base class for custom diffusion models with C++ callbacks.

    Inherits from the C++ PyDiffusionModelBase and implements custom diffusion logic
    via callbacks. Works in single-threaded mode and is faster than a pure Python
    implementation. Multithreaded mode is limited by the Python GIL and cannot truly
    run in parallel.

    Attributes:
        graph: Graph object.
        seeds: Set of seed nodes.
        num_nodes: Number of nodes.

    Example:
        >>> from pynetim.diffusion_model import BaseCallbackDiffusionModel
        >>>
        >>> class MyICModel(BaseCallbackDiffusionModel):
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
        ...                 for neighbor, weight in self.graph.out_neighbors(node):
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
        >>> avg = model.run_monte_carlo_diffusion(mc_rounds=1000, random_seed=42)
    """

    def run_single_trial(
        self,
        seeds: List[int],
        random_seed: int
    ) -> Tuple[int, Set[int], List[int]]:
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

        Raises:
            NotImplementedError: Raised when a subclass does not implement this method.

        Note:
            This method is called back from the C++ layer, so its signature must stay consistent.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement run_single_trial(seeds, random_seed)"
        )
