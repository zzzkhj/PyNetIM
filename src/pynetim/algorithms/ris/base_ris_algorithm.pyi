"""Base RIS algorithm module, providing the foundational framework for Reverse Influence Sampling."""

from typing import Set, Optional
from ..graph import IMGraph

class BaseRISAlgorithm:
    """Base class for RIS (Reverse Influence Sampling) algorithms.

    RIS is a foundational framework for a class of influence maximization algorithms that estimate node influence via reverse sampling.
    Main steps:
    1. Generate reverse reachable sets (RR Sets)
    2. Use a greedy strategy to select nodes covering the most RR sets

    This class provides a unified interface for algorithms such as TIM, IMM, and OPIM.

    Attributes:
        graph: Input graph object.
        seeds: Seed node set.
        model: Diffusion model name ('IC' or 'LT').

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import BaseRISAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = BaseRISAlgorithm(graph, model='IC')
        >>> seeds = algo.run(k=10, num_rr_sets=10000)

    References:
        Wang, C., Chen, W., & Wang, Y. (2012). Scalable Influence Maximization
        for Independent Cascade Model in Large Social Networks. Data Mining
        and Knowledge Discovery, 25(3), 545-576.
    """

    def __init__(self, graph: IMGraph, model: str, random_seed: Optional[int] = None,
                 verbose: bool = False) -> None:
        """Initialize the RIS algorithm base class.

        Args:
            graph: Input graph object.
            model: Diffusion model name, supports 'IC' or 'LT'.
            random_seed: Random seed; defaults to None (random each time).
            verbose: Whether to show key process logs; defaults to False.
        """
        ...

    def run(self, k: int, num_rr_sets: int) -> Set[int]:
        """Run the RIS algorithm to select seed nodes.

        Uses a fixed number of RR sets for greedy selection.

        Args:
            k: Number of seed nodes to select.
            num_rr_sets: Number of RR sets to sample.

        Returns:
            Set[int]: Set of selected seed nodes.
        """
        ...

    def get_seeds(self) -> Set[int]:
        """Get the seed set selected in the last run.

        Returns:
            Set[int]: Seed node set.
        """
        ...
