"""Type stubs for C++ bindings of the SIR diffusion model."""

from typing import Set, TYPE_CHECKING

if TYPE_CHECKING:
    from ..graph import IMGraph

class SusceptibleInfectedRecoveredModel:
    """SIR epidemic spreading model for simulating susceptible-infected-recovered propagation.

    At each time step, infected nodes first try to infect susceptible neighbors with probability beta,
    then currently infected nodes recover with probability gamma; newly infected nodes do not participate in recovery in the same step.
    """

    def __init__(self, graph: 'IMGraph', seeds: Set[int], beta: float, gamma: float, record_activated: bool = False, record_activation_frequency: bool = False) -> None:
        """Construct the SIR model.

        Args:
            graph: Graph object.
            seeds: Initial infected node set.
            beta: Infection probability; must be in (0, 1].
            gamma: Recovery probability; must be in (0, 1].
            record_activated: Whether to record infected/recovered nodes; defaults to False.
            record_activation_frequency: Whether to record infection/recovery frequency; defaults to False.
        """
        ...

    def set_seeds(self, new_seeds: Set[int]) -> None:
        """Update the infected node set.

        Args:
            new_seeds: New infected node set.
        """
        ...

    def set_beta(self, beta: float) -> None:
        """Set the infection probability.

        Args:
            beta: Infection probability.
        """
        ...

    def set_gamma(self, gamma: float) -> None:
        """Set the recovery probability.

        Args:
            gamma: Recovery probability.
        """
        ...

    def set_record_activated(self, record: bool) -> None:
        """Enable or disable recording of infected/recovered nodes.

        Args:
            record: Whether to record infected/recovered nodes.
        """
        ...

    def set_record_activation_frequency(self, record: bool) -> None:
        """Enable or disable recording of infection/recovery frequency.

        Args:
            record: Whether to record infection/recovery frequency.
        """
        ...

    def run_single_simulation(self, random_seed: int | None = None) -> int:
        """Run a single propagation simulation.

        Args:
            random_seed: Random seed for reproducible results. If None, uses a true random seed.

        Returns:
            int: Number of infected+recovered nodes in this simulation.
        """
        ...

    def get_activated_nodes(self) -> Set[int]:
        """Get the set of infected+recovered nodes from the last simulation.

        Returns:
            Set[int]: Infected+recovered node set. Only valid when record_activated is True.
        """
        ...

    def get_activation_frequency(self) -> list[int]:
        """Get the infection/recovery frequency of each node.

        Returns:
            list[int]: Infection/recovery frequency list; index i is the number of times node i was infected or recovered.
        """
        ...

    def run_monte_carlo_diffusion(self, mc_rounds: int, random_seed: int | None = None, use_multithread: bool = False, num_threads: int = 0, normalize: bool = False) -> float:
        """Run Monte Carlo simulations and compute the average number of infected+recovered nodes.

        Args:
            mc_rounds: Number of Monte Carlo rounds; 1000-10000 is recommended.
            random_seed: Random seed for reproducible results. If None, uses a true random seed.
            use_multithread: Whether to enable multithreading; defaults to False.
            num_threads: Number of threads; must be greater than 0 when use_multithread=True.
            normalize: Whether to normalize the result (divide by the number of graph nodes); defaults to False.

        Returns:
            float: Average number of infected+recovered nodes. If normalize=True, returns the normalized infection ratio.

        Raises:
            ValueError: Raised when use_multithread=True but num_threads <= 0.
        """
        ...
