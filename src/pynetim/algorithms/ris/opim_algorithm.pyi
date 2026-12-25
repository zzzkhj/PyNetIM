"""OPIM algorithm module, providing the Online Processing for Influence Maximization algorithm."""

from typing import Set, Optional
from ..graph import IMGraph

class OPIMAlgorithm:
    """Online Processing for Influence Maximization algorithm.

    OPIM uses two independent groups of RR sets:
    - R1 is used to greedily select seed nodes
    - R2 is used to verify the influence of the selected seeds

    The algorithm provides provable approximation guarantees, making it suitable for scenarios requiring theoretical guarantees.

    Attributes:
        graph: Input graph object.
        seeds: Seed node set.
        model: Diffusion model name ('IC' or 'LT').

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import OPIMAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = OPIMAlgorithm(graph, model='IC')
        >>> seeds = algo.run(k=10, num_rr_sets=10000)
        >>> approx = algo.get_approximation()

    References:
        Tang, J., Tang, X., Xiao, X., & Yuan, J. (2018). Online Processing
        Algorithms for Influence Maximization. Proceedings of the ACM SIGMOD
        International Conference on Management of Data, 991-1005.
    """

    def __init__(self, graph: IMGraph, model: str, random_seed: Optional[int] = None,
                 verbose: bool = False) -> None:
        """Initialize the OPIM algorithm.

        Args:
            graph: Input graph object.
            model: Diffusion model name, supports 'IC' or 'LT'.
            random_seed: Random seed; defaults to None (random each time).
            verbose: Whether to show key process logs; defaults to False.
        """
        ...

    def run(self, k: int, num_rr_sets: int, delta: float = -1.0) -> Set[int]:
        """Run the OPIM algorithm to select seed nodes.

        OPIM uses a fixed number of RR sets to maximize the approximation guarantee.

        Args:
            k: Number of seed nodes to select.
            num_rr_sets: Total number of RR sets to sample (split evenly between R1 and R2).
            delta: Failure probability parameter; defaults to 1/n.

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

    def get_approximation(self) -> float:
        """Get the approximation guarantee value of the last run.

        Returns:
            float: Approximation guarantee value α.
        """
        ...

    def get_influence(self) -> float:
        """Get the influence estimate of the last run (via the R2 verification set).

        Returns:
            float: Influence estimate.
        """
        ...


class OPIMCAlgorithm(OPIMAlgorithm):
    """OPIM-C adaptive sampling algorithm.

    OPIM-C is an adaptive version of OPIM that iteratively increases the number of RR sets until the (1-1/e-ε) approximation guarantee is reached.

    The algorithm automatically determines the sample size, making it suitable for scenarios requiring a specific accuracy guarantee.

    Attributes:
        graph: Input graph object.
        seeds: Seed node set.
        model: Diffusion model name ('IC' or 'LT').

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import OPIMCAlgorithm
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = OPIMCAlgorithm(graph, model='IC')
        >>> seeds = algo.run(k=10, epsilon=0.1)

    References:
        Tang, J., Tang, X., Xiao, X., & Yuan, J. (2018). Online Processing
        Algorithms for Influence Maximization. Proceedings of the ACM SIGMOD
        International Conference on Management of Data, 991-1005.
    """

    def __init__(self, graph: IMGraph, model: str, random_seed: Optional[int] = None,
                 verbose: bool = False) -> None:
        """Initialize the OPIM-C algorithm.

        Args:
            graph: Input graph object.
            model: Diffusion model name, supports 'IC' or 'LT'.
            random_seed: Random seed; defaults to None (random each time).
            verbose: Whether to show key process logs; defaults to False.
        """
        ...

    def run(self, k: int, epsilon: float, delta: float = -1.0) -> Set[int]:
        """Run the OPIM-C algorithm to select seed nodes.

        OPIM-C automatically and iteratively increases the number of RR sets until the target approximation guarantee is reached.

        Args:
            k: Number of seed nodes to select.
            epsilon: Error threshold; the algorithm returns a (1-1/e-ε)-approximate solution.
            delta: Failure probability parameter; defaults to 1/n.

        Returns:
            Set[int]: Set of selected seed nodes.
        """
        ...
