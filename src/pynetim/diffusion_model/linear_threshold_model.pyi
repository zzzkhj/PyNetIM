"""Type stubs for C++ bindings of the Linear Threshold (LT) diffusion model."""

from typing import Set, TYPE_CHECKING

if TYPE_CHECKING:
    from ..graph import IMGraph

class LinearThresholdModel:
    """Linear Threshold model (LT) for opinion propagation simulation.

    Each node samples a threshold uniformly at random from [theta_l, theta_h] at the start of each simulation;
    thresholds remain fixed during diffusion, and the weights of activated in-neighbors accumulate across steps;
    a node is activated when its threshold is reached. Thresholds are resampled and accumulations cleared each Monte Carlo round.
    """

    def __init__(self, graph: 'IMGraph', seeds: Set[int], theta_l: float = 0.0, theta_h: float = 1.0, record_activated: bool = False, record_activation_frequency: bool = False) -> None:
        """Construct the Linear Threshold model.

        Args:
            graph: Graph object.
            seeds: Initial seed node set.
            theta_l: Lower bound of thresholds; defaults to 0.0.
            theta_h: Upper bound of thresholds; defaults to 1.0.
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
            random_seed: Random seed for reproducible results. If None, uses a true random seed.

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
            random_seed: Random seed for reproducible results. If None, uses a true random seed.
            use_multithread: Whether to enable multithreading; defaults to False.
            num_threads: Number of threads; must be greater than 0 when use_multithread=True.
            normalize: Whether to normalize the result (divide by the number of graph nodes); defaults to False.

        Returns:
            float: Average number of activated nodes. If normalize=True, returns the normalized influence ratio.

        Raises:
            ValueError: Raised when use_multithread=True but num_threads <= 0.
        """
        ...
