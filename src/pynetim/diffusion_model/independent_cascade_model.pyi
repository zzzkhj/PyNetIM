"""Type stubs for C++ bindings of the Independent Cascade (IC) diffusion model."""

from typing import Set, TYPE_CHECKING

if TYPE_CHECKING:
    from ..graph import IMGraph

class IndependentCascadeModel:
    """Independent Cascade model (IC) for simulating influence propagation in social networks.

    Each activated node tries to activate its inactive neighbors with the edge weight as the probability.
    """

    def __init__(self, graph: 'IMGraph', seeds: Set[int], record_activated: bool = False, record_activation_frequency: bool = False) -> None:
        """Construct the Independent Cascade model.

        Args:
            graph: Graph object.
            seeds: Initial seed node set.
            record_activated: Whether to record activated nodes; defaults to False.
            record_activation_frequency: Whether to record activation frequency; defaults to False.
        """
        ...

    def set_seeds(self, new_seeds: Set[int]) -> None:
        """Update the seed node set.

        Args:
            new_seeds: New seed node set.
        """
        ...

    def set_record_activated(self, record: bool) -> None:
        """Enable or disable recording of activated nodes.

        Args:
            record: Whether to record activated nodes.
        """
        ...

    def set_record_activation_frequency(self, record: bool) -> None:
        """Enable or disable recording of activation frequency.

        Args:
            record: Whether to record activation frequency.
        """
        ...

    def run_single_simulation(self, random_seed: int | None = None) -> int:
        """Run a single propagation simulation.

        Args:
            random_seed: Random seed for reproducible results. If None, uses the global seed (if set) or a true random seed; negative values raise ValueError.

        Returns:
            int: Number of nodes activated in this simulation.
        """
        ...

    def get_activated_nodes(self) -> Set[int]:
        """Get the set of activated nodes from the last simulation.

        Returns:
            Set[int]: Activated node set. Only valid when record_activated is True.
        """
        ...

    def get_activation_frequency(self) -> list[int]:
        """Get the activation frequency of each node.

        Returns:
            list[int]: Activation frequency list; index i is the number of times node i was activated.
        """
        ...

    def run_monte_carlo_diffusion(self, mc_rounds: int, random_seed: int | None = None, use_multithread: bool = False, num_threads: int = 0, normalize: bool = False) -> float:
        """Run Monte Carlo simulations and compute the average influence.

        Args:
            mc_rounds: Number of Monte Carlo rounds; 1000-10000 is recommended.
            random_seed: Random seed for reproducible results. If None, uses the global seed (if set) or a true random seed; negative values raise ValueError.
            use_multithread: Whether to enable multithreading; defaults to False.
            num_threads: Number of threads; must be greater than 0 when use_multithread=True.
            normalize: Whether to normalize the result (divide by the number of graph nodes); defaults to False.

        Returns:
            float: Average number of activated nodes. If normalize=True, returns the normalized influence ratio.

        Raises:
            ValueError: Raised when use_multithread=True but num_threads <= 0.
        """
        ...
