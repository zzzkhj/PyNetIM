"""Type stubs for C++ bindings of the SI diffusion model."""

from typing import Set, TYPE_CHECKING

if TYPE_CHECKING:
    from ..graph import IMGraph

class SusceptibleInfectedModel:
    """SI epidemic spreading model for simulating susceptible-infected propagation.

    At each time step, all infected nodes try to infect susceptible neighbors with probability beta;
    once infected, nodes remain infected permanently and continue spreading at each time step.
    """

    def __init__(self, graph: 'IMGraph', seeds: Set[int], beta: float, max_steps: int = 0, record_activated: bool = False, record_activation_frequency: bool = False) -> None:
        """Construct the SI model.

        Args:
            graph: Graph object.
            seeds: Initial infected node set.
            beta: Infection probability; must be in (0, 1].
            max_steps: Maximum propagation steps; 0 means unlimited; defaults to 0.
            record_activated: Whether to record infected nodes; defaults to False.
            record_activation_frequency: Whether to record infection frequency; defaults to False.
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

    def set_max_steps(self, max_steps: int) -> None:
        """Set the maximum propagation steps.

        Args:
            max_steps: Maximum propagation steps.
        """
        ...

    def set_record_activated(self, record: bool) -> None:
        """Enable or disable recording of infected nodes.

        Args:
            record: Whether to record infected nodes.
        """
        ...

    def set_record_activation_frequency(self, record: bool) -> None:
        """Enable or disable recording of infection frequency.

        Args:
            record: Whether to record infection frequency.
        """
        ...

    def run_single_simulation(self, random_seed: int | None = None) -> int:
        """Run a single propagation simulation.

        Args:
            random_seed: Random seed for reproducible results. If None, uses the global seed (if set) or a true random seed; negative values raise ValueError.

        Returns:
            int: Number of nodes infected in this simulation.
        """
        ...

    def get_activated_nodes(self) -> Set[int]:
        """Get the set of infected nodes from the last simulation.

        Returns:
            Set[int]: Infected node set. Only valid when record_activated is True.
        """
        ...

    def get_activation_frequency(self) -> list[int]:
        """Get the infection frequency of each node.

        Returns:
            list[int]: Infection frequency list; index i is the number of times node i was infected.
        """
        ...

    def run_monte_carlo_diffusion(self, mc_rounds: int, random_seed: int | None = None, use_multithread: bool = False, num_threads: int = 0, normalize: bool = False) -> float:
        """Run Monte Carlo simulations and compute the average number of infections.

        Args:
            mc_rounds: Number of Monte Carlo rounds; 1000-10000 is recommended.
            random_seed: Random seed for reproducible results. If None, uses the global seed (if set) or a true random seed; negative values raise ValueError.
            use_multithread: Whether to enable multithreading; defaults to False.
            num_threads: Number of threads; must be greater than 0 when use_multithread=True.
            normalize: Whether to normalize the result (divide by the number of graph nodes); defaults to False.

        Returns:
            float: Average number of infected nodes. If normalize=True, returns the normalized infection ratio.

        Raises:
            ValueError: Raised when use_multithread=True but num_threads <= 0.
        """
        ...
