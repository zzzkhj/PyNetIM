"""IMM algorithm module, providing the Influence Maximization via Martingales algorithm."""

from typing import Set, Optional
from ..graph import IMGraph

class IMMAlgorithm:
    """Influence Maximization via Martingales algorithm.

    IMM is an efficient RIS algorithm that uses martingale theory to provide theoretical guarantees.
    Compared with TIM, IMM uses fewer RR sets to achieve the same accuracy.

    The algorithm automatically determines the required number of RR sets, making it suitable for scenarios requiring theoretical guarantees.

    Attributes:
        graph: Input graph object.
        seeds: Seed node set.
        model: Diffusion model name ('IC' or 'LT').

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import IMMAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = IMMAlgorithm(graph, model='IC')
        >>> seeds = algo.run(k=10)

    References:
        Tang, Y., Shi, Y., & Xiao, X. (2015). Influence Maximization in
        Near-Linear Time: A Martingale Approach. Proceedings of the ACM
        SIGMOD International Conference on Management of Data, 1539-1554.
    """

    def __init__(self, graph: IMGraph, model: str, epsilon: float = 0.5,
                 l: int = 1, random_seed: Optional[int] = None,
                 verbose: bool = False) -> None:
        """Initialize the IMM algorithm.

        Args:
            graph: Input graph object.
            model: Diffusion model name, supports 'IC' or 'LT'.
            epsilon: Approximation error parameter; defaults to 0.5.
            l: Bias parameter; defaults to 1.
            random_seed: Random seed; defaults to None (random each time).
            verbose: Whether to show key process logs; defaults to False.
        """
        ...

    def run(self, k: int) -> Set[int]:
        """Run the IMM algorithm to select seed nodes.

        IMM automatically determines the required number of RR sets to guarantee a (1-1/e-ε) approximation.

        Args:
            k: Number of seed nodes to select.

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
