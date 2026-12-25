"""TIM algorithm module, providing the Two-phase Influence Maximization algorithm."""

from typing import Set, Optional
from ..graph import IMGraph

class TIMAlgorithm:
    """Two-phase Influence Maximization algorithm.

    TIM is a classic RIS algorithm performed in two phases:
    1. Estimate a lower bound on the optimal solution
    2. Generate enough RR sets and greedily select nodes

    The algorithm provides a (1-1/e-ε) approximation guarantee.

    Attributes:
        graph: Input graph object.
        seeds: Seed node set.
        model: Diffusion model name ('IC' or 'LT').

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import TIMAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = TIMAlgorithm(graph, model='IC')
        >>> seeds = algo.run(k=10)

    References:
        Tang, Y., Xiao, X., & Shi, Y. (2014). Influence Maximization:
        Near-Optimal Time Complexity Meets Practical Efficiency.
        Proceedings of the ACM SIGMOD International Conference on Management
        of Data, 921-936.
    """

    def __init__(self, graph: IMGraph, model: str, epsilon: float = 0.5,
                 l: int = 1, random_seed: Optional[int] = None,
                 verbose: bool = False) -> None:
        """Initialize the TIM algorithm.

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
        """Run the TIM algorithm to select seed nodes.

        TIM runs in two phases and provides a (1-1/e-ε) approximation guarantee.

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


class TIMPlusAlgorithm:
    """Improved TIM+ algorithm.

    TIM+ is an improved version of TIM that uses a more efficient sampling strategy in the second phase.
    Compared with TIM, TIM+ can reduce the number of samples in some cases.

    This algorithm also provides a (1-1/e-ε) approximation guarantee.

    Attributes:
        graph: Input graph object.
        seeds: Seed node set.
        model: Diffusion model name ('IC' or 'LT').

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import TIMPlusAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = TIMPlusAlgorithm(graph, model='IC')
        >>> seeds = algo.run(k=10)

    References:
        Tang, Y., Xiao, X., & Shi, Y. (2014). Influence Maximization:
        Near-Optimal Time Complexity Meets Practical Efficiency.
        Proceedings of the ACM SIGMOD International Conference on Management
        of Data, 921-936.
    """

    def __init__(self, graph: IMGraph, model: str, epsilon: float = 0.5,
                 l: int = 1, random_seed: Optional[int] = None,
                 verbose: bool = False) -> None:
        """Initialize the TIM+ algorithm.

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
        """Run the TIM+ algorithm to select seed nodes.

        TIM+ runs in two phases and provides a (1-1/e-ε) approximation guarantee.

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
