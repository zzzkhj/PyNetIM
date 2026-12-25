"""Base module for population optimization algorithms."""

from __future__ import annotations

from typing import Set, TYPE_CHECKING

from ..base_algorithm import BaseAlgorithm

if TYPE_CHECKING:
    from ...graph import IMGraph


class BasePopulationAlgorithm(BaseAlgorithm):
    """Base class for population optimization algorithms.

    Provides a foundational framework for population evolution-based influence
    maximization algorithms, including population management, fitness evaluation,
    and evolutionary operations.

    Applicable algorithms:
        - Genetic Algorithm
        - Grey Wolf Optimizer
        - Particle Swarm Optimization
        - Ant Colony Optimization

    Attributes:
        pop_size: Population size.
        max_iter: Maximum number of iterations.
        mc_rounds: Number of Monte Carlo simulation rounds (used for fitness evaluation).
        population: List of population individuals.
        population_fitness: List of population fitness values.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import BasePopulationAlgorithm
        >>>
        >>> class MyGA(BasePopulationAlgorithm):
        ...     def run(self, k):
        ...         self._init_population(k)
        ...         for _ in range(self.max_iter):
        ...             self._evolution_step(k)
        ...         return self.best_individual
        ...
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = MyGA(graph, pop_size=20, max_iter=50, diffusion_model='IC')
        >>> seeds = algo.run(k=10)
    """

    def __init__(
        self,
        graph: 'IMGraph',
        pop_size: int = 20,
        max_iter: int = 50,
        diffusion_model: str = 'IC',
        mc_rounds: int = 100,
        **kwargs
    ):
        """Initialize the base population optimization algorithm.

        Args:
            graph: Input graph object.
            pop_size: Population size, defaults to 20.
            max_iter: Maximum number of iterations, defaults to 50.
            diffusion_model: Name of the diffusion model, supports 'IC' or 'LT', defaults to 'IC'.
            mc_rounds: Number of Monte Carlo simulation rounds, defaults to 100.
            **kwargs: Additional parameters passed to the parent class.
        """
        super().__init__(graph, diffusion_model, **kwargs)

        self.pop_size = pop_size
        self.max_iter = max_iter
        self.mc_rounds = mc_rounds

        self.population = None
        self.population_fitness = None
        self.best_individual = None
        self.best_fitness = -1

    def run(self, k: int) -> Set[int]:
        """Run the algorithm to select seed nodes.

        Subclasses must implement this method to define the specific evolutionary logic.

        Args:
            k: Number of seed nodes to select.

        Returns:
            Set[int]: Set of selected seed nodes.

        Raises:
            NotImplementedError: Raised when a subclass does not implement this method.
        """
        raise NotImplementedError

    def _init_population(self, k: int):
        """Initialize the population.

        Subclasses must implement this method to define the population initialization logic.

        Args:
            k: Number of seed nodes.

        Raises:
            NotImplementedError: Raised when a subclass does not implement this method.
        """
        raise NotImplementedError

    def _evaluate_fitness(self, individual) -> float:
        """Evaluate individual fitness.

        Uses the diffusion model to run Monte Carlo simulations to evaluate the
        influence spread of the individual (seed set).

        Args:
            individual: Individual (set of seed nodes).

        Returns:
            float: Fitness value (influence spread scope).
        """
        if not individual or len(individual) == 0:
            return 0.0

        model = self.diffusion_model(self.graph, individual)
        spread = model.run_monte_carlo_diffusion(self.mc_rounds)
        return spread

    def _evolution_step(self, k: int):
        """Perform one evolution step.

        Subclasses must implement this method to define the evolutionary operation logic.

        Args:
            k: Number of seed nodes.

        Raises:
            NotImplementedError: Raised when a subclass does not implement this method.
        """
        raise NotImplementedError

    def _check_convergence(self) -> bool:
        """Check whether convergence has been reached.

        Subclasses can override this method to define the convergence condition.

        Returns:
            bool: Whether converged.
        """
        return False

    def _update_best(self, individual, fitness: float):
        """Update the best individual.

        Args:
            individual: Individual.
            fitness: Fitness value.
        """
        if fitness > self.best_fitness:
            self.best_fitness = fitness
            self.best_individual = individual
