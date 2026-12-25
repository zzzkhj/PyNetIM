"""Base class for influence maximization algorithms."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Set

if TYPE_CHECKING:
    from ..graph import IMGraph
    from ..diffusion_model import IndependentCascadeModel, LinearThresholdModel


class BaseAlgorithm:
    """Base class for influence maximization algorithms.

    Provides a foundational framework for various influence maximization
    algorithm implementations, including the graph structure and diffusion
    model, as well as core methods that subclasses must implement.

    Attributes:
        graph: Input graph object.
        seeds: List of seed nodes (in selection order).
        diffusion_model: Diffusion model class.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import BaseAlgorithm
        >>>
        >>> class MyAlgorithm(BaseAlgorithm):
        ...     def run(self, k):
        ...         return set(range(k))
        ...
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = MyAlgorithm(graph, diffusion_model='IC')
        >>> seeds = algo.run(k=10)
    """

    def __init__(self, graph: 'IMGraph', diffusion_model: str = None):
        """Initialize the base algorithm.

        Args:
            graph: Input graph object.
            diffusion_model: Name of the diffusion model, supports 'IC' or 'LT', defaults to None.

        Raises:
            ValueError: Raised when diffusion_model is not 'IC' or 'LT'.
        """
        self.graph = graph
        self.seeds: List[int] = []

        if diffusion_model is not None:
            from ..diffusion_model import IndependentCascadeModel, LinearThresholdModel

            if diffusion_model == 'IC':
                self.diffusion_model = IndependentCascadeModel
            elif diffusion_model == 'LT':
                self.diffusion_model = LinearThresholdModel
            else:
                raise ValueError("Unsupported model: please choose 'IC' or 'LT'")
        else:
            self.diffusion_model = None

    def run(self, k: int) -> Set[int]:
        """Execute the algorithm to select seed nodes.

        Subclasses must implement this method to define the specific algorithm logic.

        Args:
            k: Number of seed nodes to select.

        Returns:
            Set[int]: Set of selected seed nodes.

        Raises:
            NotImplementedError: Raised when a subclass does not implement this method.
        """
        raise NotImplementedError

    def get_seeds(self) -> Set[int]:
        """Get the set of seeds selected by the last run (unordered).

        Returns:
            Set[int]: Set of seed nodes.
        """
        return set(self.seeds)

    def get_seeds_ordered(self) -> List[int]:
        """Get the list of seeds selected by the last run (in selection order).

        Returns:
            List[int]: List of seed nodes in selection order.
        """
        return list(self.seeds)
