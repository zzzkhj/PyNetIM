"""
SADPEA: Structure-aware Dual Probability Evolutionary Adaptive Algorithm

Structure-aware dual probability evolutionary adaptive algorithm.
"""

import copy
import math
import random
from typing import Dict, List, Set, Tuple, Optional
import numpy as np

from ...graph import IMGraph
from .base_population import BasePopulationAlgorithm


class SADPEAAlgorithm(BasePopulationAlgorithm):
    """Structure-aware dual probability evolutionary adaptive algorithm

    Two-stage algorithm framework:
        1. Evolutionary algorithm stage: mutation and crossover of dual-probability pools
        2. Simulated annealing stage: adaptive temperature adjustment

    This is a budget-constrained influence maximization algorithm that computes the budget internally.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms.population import SADPEAAlgorithm
        >>>
        >>> # Create a graph
        >>> edges = [(0, 1, 0.1), (0, 2, 0.15), (1, 2, 0.2)]
        >>> graph = IMGraph(edges, directed=True)
        >>>
        >>> # Initialize the algorithm
        >>> algo = SADPEAAlgorithm(graph, pop_size=20, max_iter=50)
        >>>
        >>> # Run the algorithm
        >>> seeds = algo.run(k=10)

    References:
        Zhu, E., Wang, H., Zhang, Y., & Ma, M. (2025). SADPEA: Structure-aware
        dual probability evolutionary adaptive algorithm for the budgeted influence
        maximization problem. Information Sciences, 699, 121784.
    """

    def __init__(
        self,
        graph: IMGraph,
        pop_size: int = 30,
        max_iter: int = 140,
        diffusion_model: str = 'IC',
        mc_rounds: int = 100,
        dp: float = 0.6,
        mp_1: float = 0.2,
        mp_2: float = 0.1,
        cp: float = 0.6,
        sa_initial_temp: float = 2000,
        sa_final_temp: float = 20,
        sa_cooling_coeff: int = 5,
        sa_iterations_per_temp: int = 20,
        node_costs: Optional[Dict[int, float]] = None,
        random_seed: Optional[int] = None
    ):
        """Initialize the SADPEAAlgorithm algorithm

        Args:
            graph: IMGraph graph object
            pop_size: Population size, defaults to 30
            max_iter: Maximum number of evolutionary generations, defaults to 140
            diffusion_model: Name of the diffusion model, supports 'IC' or 'LT', defaults to 'IC'
            mc_rounds: Number of Monte Carlo simulation rounds, defaults to 100
            dp: Initialization perturbation probability, defaults to 0.6
            mp_1: Mutation probability for high-cost nodes, defaults to 0.2
            mp_2: Mutation probability for low-cost nodes, defaults to 0.1
            cp: Crossover probability, defaults to 0.6
            sa_initial_temp: Initial simulated annealing temperature, defaults to 2000
            sa_final_temp: Final simulated annealing temperature, defaults to 20
            sa_cooling_coeff: Simulated annealing cooling coefficient, defaults to 5
            sa_iterations_per_temp: Number of iterations per temperature, defaults to 20
            node_costs: Dictionary of node costs; if None, computed using degree centrality
            random_seed: Random seed for result reproducibility
        """
        if isinstance(pop_size, bool) or not isinstance(pop_size, int) or pop_size < 1:
            raise ValueError("pop_size must be a positive integer")
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if isinstance(mc_rounds, bool) or not isinstance(mc_rounds, int) or mc_rounds < 1:
            raise ValueError("mc_rounds must be a positive integer")
        if isinstance(sa_iterations_per_temp, bool) or not isinstance(sa_iterations_per_temp, int) or sa_iterations_per_temp < 1:
            raise ValueError("sa_iterations_per_temp must be a positive integer")
        if sa_initial_temp <= 0 or sa_final_temp <= 0 or sa_cooling_coeff <= 0:
            raise ValueError("Simulated annealing temperature parameters must be positive")
        for name, value in (("dp", dp), ("mp_1", mp_1), ("mp_2", mp_2), ("cp", cp)):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be within [0, 1]")

        super().__init__(graph, pop_size, max_iter, diffusion_model, mc_rounds)

        self.dp = dp
        self.mp_1 = mp_1
        self.mp_2 = mp_2
        self.cp = cp
        self.sa_initial_temp = sa_initial_temp
        self.sa_final_temp = sa_final_temp
        self.sa_cooling_coeff = sa_cooling_coeff
        self.sa_iterations_per_temp = sa_iterations_per_temp

        # Use a local random number generator to avoid polluting the global random state
        self._rng = random.Random(random_seed)
        self._np_rng = np.random.default_rng(random_seed)

        # Number of nodes
        self.num_nodes = graph.num_nodes

        # Node costs
        self.node_costs = self._init_node_costs(node_costs)

        # Node influence evaluation (used for initialization and ranking)
        self.node_influence = self._calculate_node_influence()

        # Population
        self.population: List[List[int]] = []

        # Candidate pool (list of nodes sorted by influence)
        self.pool_list = self._create_candidate_pool()

    def _init_node_costs(self, node_costs: Optional[Dict[int, float]]) -> Dict[int, float]:
        """Initialize node costs

        If no costs are provided, they are computed using degree centrality.
        Formula: node_cost = 1 + degree * 0.01

        Args:
            node_costs: Custom node cost dictionary; if None, computed automatically

        Returns:
            Dict[int, float]: Node cost dictionary mapping node ID to cost.
        """
        if node_costs is not None:
            costs = {}
            for node in range(self.num_nodes):
                if node not in node_costs:
                    raise ValueError(f"node_costs is missing the cost of node {node}")
                cost = node_costs[node]
                if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost <= 0:
                    raise ValueError(f"The cost of node {node} must be a positive finite number, current value: {cost}")
                costs[node] = float(cost)
            return costs

        costs = {}
        for node in range(self.num_nodes):
            degree = self.graph.out_degree(node)
            costs[node] = 1 + degree * 0.01

        return costs

    def _calculate_node_influence(self) -> Dict[int, float]:
        """Compute node influence

        Uses Two-hop Mixed Degree Decomposition (MDD).

        Returns:
            Dict[int, float]: Node influence dictionary mapping node ID to MDD influence value.
        """
        node_dict = {}
        mdd_dict = {}
        if self.num_nodes <= 0:
            return mdd_dict

        # Stage 1: Compute initial MDD values
        average = 0.09995
        variance = 0.01

        for node in range(self.num_nodes):
            # Random activation probability
            activate_weight = self._np_rng.normal(average, variance)
            while activate_weight < 0.001 or activate_weight > 0.2:
                activate_weight = self._np_rng.normal(average, variance)

            # Compute two-hop neighbor influence
            node_index = 0
            neighbors = self.graph.out_neighbors(node)
            for neighbor in neighbors:
                node_index += 1
                neighbor_degree = self.graph.out_degree(neighbor)
                node_index += activate_weight * neighbor_degree

            node_dict[node] = [node_index, set(neighbors)]

        # Stage 2: Iterative decomposition
        temp_nodes = set(range(self.num_nodes))
        rank = 1
        factor = 0.7  # Parameter from the original code

        while len(mdd_dict) < self.num_nodes:
            little_node_list = []
            little_node_neighbor = set()

            for key, value in list(node_dict.items()):
                if value[0] <= rank:
                    mdd_dict[key] = value[0]
                    little_node_list.append(key)
                    little_node_neighbor = little_node_neighbor.union(value[1])

            little_node_neighbor = little_node_neighbor.difference(little_node_list)

            for del_node in little_node_list:
                if del_node in node_dict:
                    node_dict.pop(del_node)
                if del_node in temp_nodes:
                    temp_nodes.remove(del_node)

            if len(little_node_list) > 0:
                for new_node in little_node_neighbor:
                    if new_node not in temp_nodes or new_node not in node_dict:
                        continue

                    activate_weight = self._np_rng.normal(average, variance)
                    while activate_weight < 0.001 or activate_weight > 0.2:
                        activate_weight = self._np_rng.normal(average, variance)

                    mdd_influence_spread = 0
                    neighbors = self.graph.out_neighbors(new_node)
                    for neighbor in neighbors:
                        if neighbor in temp_nodes:
                            mdd_influence_spread += 1
                            neighbor_degree = self.graph.out_degree(neighbor)
                            mdd_influence_spread += activate_weight * neighbor_degree
                        else:
                            mdd_influence_spread += factor
                            neighbor_degree = self.graph.out_degree(neighbor)
                            mdd_influence_spread += factor * activate_weight * neighbor_degree

                    node_dict[new_node] = [mdd_influence_spread,
                                          set(neighbors).intersection(temp_nodes)]

                little_node_list.clear()
                little_node_neighbor.clear()
            else:
                rank += 0.5

        return mdd_dict

    def _create_candidate_pool(self) -> List[int]:
        """Create the candidate pool

        Sorted by influence/cost ratio
        """
        mdd_list = [(node, influence / self.node_costs[node])
                    for node, influence in self.node_influence.items()]
        mdd_list.sort(key=lambda x: x[1], reverse=True)

        return [x[0] for x in mdd_list]

    def _fitness_function(self, seed_set: Set[int]) -> float:
        """Fitness function

        fitness_function_3
        Computes the influence spread of a seed set (using random activation probabilities)
        """
        influence_spread = 0
        neighbor_dict = {}

        average = 0.09995
        variance = 0.01

        # Compute directly activated neighbors
        for node in seed_set:
            influence_spread += 1
            neighbors = self.graph.out_neighbors(node)
            for neighbor in neighbors:
                # Get edge weight
                weight = self.graph.get_edge_weight(node, neighbor)
                if neighbor in neighbor_dict:
                    neighbor_dict[neighbor].append(weight)
                else:
                    neighbor_dict[neighbor] = [weight]

        # Compute the activation probability of neighbors
        for key, weights in neighbor_dict.items():
            neighbor_influence_spread = 1
            for weight in weights:
                neighbor_influence_spread *= (1 - weight)

            neighbor_influence_spread = 1 - neighbor_influence_spread

            # Random activation weight
            activate_weight = self._np_rng.normal(average, variance)
            while activate_weight < 0.001 or activate_weight > 0.2:
                activate_weight = self._np_rng.normal(average, variance)

            out_degree = self.graph.out_degree(key)
            neighbor_influence_spread *= (1 + out_degree * activate_weight)
            influence_spread += neighbor_influence_spread

        return influence_spread

    def _low_bound_cost(self, pool: List[int]) -> float:
        """Compute the lower bound of node cost

        low_bound_cost
        """
        if not pool:
            return 0.0
        budget_rank = [(node, self.node_costs[node]) for node in pool]
        budget_rank.sort(key=lambda x: x[1], reverse=False)

        if len(budget_rank) <= 20:
            return budget_rank[0][1]
        else:
            min_budget = 0
            min_len = max(1, int(0.05 * len(budget_rank)))
            for i in range(min_len):
                min_budget += budget_rank[i][1]

            return min_budget / min_len

    def _initialize_population(self, budget: float) -> List[List[int]]:
        """Initialize the population

        Initialization logic
        """
        n = self.num_nodes
        if n <= 0:
            return []
        k = min(n, max(1, int(budget / 2)))  # Initial seed set size, at least 1

        initial_pop = []

        for _ in range(self.pop_size):
            # Random range computation (following the original formula)
            p = self._rng.uniform(0.1, 0.5)
            if n - k <= 0:
                random_range = k
            else:
                random_range = k + n * math.pow(budget / (2 * (n - k)), 1 - p) * math.sin(math.pi * p / 2)
            random_range = max(k, min(int(random_range), len(self.pool_list)))  # Ensure the range is valid
            random_range_list = self.pool_list[:random_range]

            # Initial individual
            initial_individuals = list(self.pool_list[:k])

            # Perturbation
            if len(random_range_list) > 0:
                for j in range(min(k, len(initial_individuals))):
                    p_div = self._rng.random()
                    if p_div < self.dp:
                        # Find candidate nodes not in initial_individuals
                        candidates = [node for node in random_range_list if node not in initial_individuals]
                        if len(candidates) > 0:
                            select_node = self._rng.choice(candidates)
                            initial_individuals[j] = select_node

            initial_pop.append(initial_individuals)

        return initial_pop

    def _evolution_stage(self, budget: float) -> Set[int]:
        """Evolutionary algorithm stage

        The first stage of two_stage_evolution_sa.
        Performs dual-probability mutation, crossover, and selection operations.

        Args:
            budget: Budget constraint

        Returns:
            Set[int]: Set of nodes in the second probability pool, used for the simulated annealing stage.
        """
        n = self.num_nodes
        if n <= 0:
            return set()
        k = min(n, max(1, int(budget / 2)))

        # Initialize the population
        self.population = self._initialize_population(budget)

        # Evolutionary iterations
        for _ in range(self.max_iter):
            # Dual-probability mutation
            mutation_pop = self._dual_probability_mutation(budget, k)

            # Crossover
            crossover_pop = self._dual_probability_crossover(mutation_pop, k)

            # Selection
            self.population = self._selection(crossover_pop)

        # Collect nodes from all individuals as the candidate pool
        pool_2_set = set()
        for individual in self.population:
            pool_2_set = pool_2_set.union(set(individual))

        return pool_2_set

    def _dual_probability_mutation(self, budget: float, k: int) -> List[List[int]]:
        """Dual-probability mutation

        Uses mp_1 for high-cost nodes and mp_2 for low-cost nodes.
        This is one of the core innovations of SADPEAAlgorithm.

        Args:
            budget: Budget constraint
            k: Number of seed nodes

        Returns:
            List[List[int]]: List of population members after mutation.
        """
        n = self.num_nodes
        mutation_pop = []
        if n <= 0:
            return mutation_pop
        k = min(n, max(1, k))

        for i in range(self.pop_size):
            if i >= len(self.population):
                break
            # Random range computation
            p = self._rng.uniform(0.1, 0.5)
            if n - k <= 0:
                random_range = k
            else:
                random_range = k + n * math.pow(budget / (2 * (n - k)), 1 - p) * math.sin(math.pi * p / 2)
            random_range = max(k, min(int(random_range), len(self.pool_list)))  # Ensure the range is valid
            random_range_list = list(self.pool_list[:random_range])

            # Sort individuals by cost
            individuals_budget_rank = [[node, self.node_costs[node]]
                                      for node in self.population[i]]
            individuals_budget_rank.sort(key=lambda x: x[1], reverse=True)
            mutation_individuals = [x[0] for x in individuals_budget_rank]

            # Dual-probability mutation
            if len(random_range_list) > 0:
                for j in range(min(k, len(mutation_individuals))):
                    # Find candidate nodes not in mutation_individuals
                    candidates = [node for node in random_range_list if node not in mutation_individuals]
                    if len(candidates) == 0:
                        break

                    if j < k / 2:
                        # High-cost node: use mp_1
                        p_mutation = self._rng.random()
                        if p_mutation < self.mp_1:
                            mutation_node = self._rng.choice(candidates)
                            idx = random_range_list.index(mutation_node)
                            # Swap
                            mutation_individuals[j], random_range_list[idx] = \
                                random_range_list[idx], mutation_individuals[j]
                    else:
                        # Low-cost node: use mp_2
                        p_mutation = self._rng.random()
                        if p_mutation < self.mp_2:
                            mutation_node = self._rng.choice(candidates)
                            idx = random_range_list.index(mutation_node)
                            # Swap
                            mutation_individuals[j], random_range_list[idx] = \
                                random_range_list[idx], mutation_individuals[j]

            mutation_pop.append(mutation_individuals)

        return mutation_pop

    def _dual_probability_crossover(self, mutation_pop: List[List[int]], k: int) -> List[List[int]]:
        """Dual-probability crossover

        Crossover logic
        """
        n = self.num_nodes
        crossover_pop = []

        for i in range(self.pop_size):
            crossover_individuals = []

            for j in range(min(k, len(mutation_pop[i]) if i < len(mutation_pop) else 0,
                              len(self.population[i]) if i < len(self.population) else 0)):
                p_crossover = self._rng.random()
                if p_crossover < self.cp:
                    # Select from the mutated individual
                    if mutation_pop[i][j] not in crossover_individuals:
                        crossover_individuals.append(mutation_pop[i][j])
                    elif self.population[i][j] not in crossover_individuals:
                        crossover_individuals.append(self.population[i][j])
                    else:
                        # Randomly select a new node
                        candidates = [node for node in self.pool_list if node not in crossover_individuals]
                        if len(candidates) > 0:
                            crossover_individuals.append(self._rng.choice(candidates))
                else:
                    # Select from the original individual
                    if self.population[i][j] not in crossover_individuals:
                        crossover_individuals.append(self.population[i][j])
                    elif mutation_pop[i][j] not in crossover_individuals:
                        crossover_individuals.append(mutation_pop[i][j])
                    else:
                        candidates = [node for node in self.pool_list if node not in crossover_individuals]
                        if len(candidates) > 0:
                            crossover_individuals.append(self._rng.choice(candidates))

            crossover_pop.append(crossover_individuals)

        return crossover_pop

    def _selection(self, mutation_pop: List[List[int]]) -> List[List[int]]:
        """Selection

        Selects individuals with higher fitness
        """
        select_pop = []
        if not self.population:
            return select_pop

        for i in range(self.pop_size):
            if i >= len(self.population):
                break
            candidate = mutation_pop[i] if i < len(mutation_pop) else self.population[i]
            initial_influence = self._fitness_function(set(self.population[i]))
            mutation_influence = self._fitness_function(set(candidate))

            if initial_influence > mutation_influence:
                select_pop.append(self.population[i])
            else:
                select_pop.append(candidate)

        return select_pop

    def _adaptive_simulated_annealing(
        self,
        budget: float,
        seed: Set[int],
        pool: Set[int]
    ) -> List[int]:
        """Adaptive simulated annealing

        adaptive_simulated_annealing.
        Adaptively adjusts temperature and operation probability based on operation success rates.

        Args:
            budget: Budget constraint
            seed: Initial seed set
            pool: Candidate node pool

        Returns:
            List[int]: List of optimized seed nodes.
        """
        # Initialize parameters
        t_f = self.sa_final_temp
        t_t = self.sa_initial_temp
        theta = self.sa_cooling_coeff
        n = self.sa_iterations_per_temp

        op1_defeat_num = 0
        op1_success_num = 0
        op2_defeat_num = 0
        op2_success_num = 0
        old_success_num = 0
        op = 0.5
        r = 0

        seed = list(seed)
        pool = list(pool)
        if not pool:
            return seed
        if not seed:
            seed.append(pool.pop(0))

        # Compute current budget
        current_budget = sum(self.node_costs[node] for node in seed)

        # Add nodes to satisfy the budget
        min_node_budget = self._low_bound_cost(pool)
        self._rng.shuffle(pool)
        for node in pool:
            if budget - current_budget < min_node_budget:
                break
            if node not in seed and self.node_costs[node] < budget - current_budget:
                seed.append(node)
                current_budget += self.node_costs[node]

        # Adaptive temperature adjustment
        while t_t > t_f:
            # Sort seeds by cost
            seed_budget_rank = [[node, self.node_costs[node]] for node in seed]
            seed_budget_rank.sort(key=lambda x: x[1], reverse=True)
            seed = [x[0] for x in seed_budget_rank]

            seed_spread = self._fitness_function(set(seed))

            for _ in range(n):
                p_op = self._rng.random()

                if p_op < op:
                    # Operation 1: high-cost nodes
                    # Find a node pair that satisfies the conditions
                    found = False
                    if not seed or not pool:
                        continue
                    for _ in range(100):  # Try at most 100 times
                        node_x = self._rng.randint(0, max(0, int(len(seed) / 2) - 1))
                        node_y = self._rng.randint(0, len(pool) - 1)

                        if (self.node_costs[pool[node_y]] - self.node_costs[seed[node_x]] < budget - current_budget
                            and pool[node_y] not in seed):
                            found = True
                            break

                    if not found:
                        continue

                    # Swap
                    seed[node_x], pool[node_y] = pool[node_y], seed[node_x]
                    seed_prime_spread = self._fitness_function(set(seed))

                    if seed_prime_spread > seed_spread:
                        r = 0
                        op1_success_num += 1
                        current_budget = (current_budget -
                                        self.node_costs[pool[node_y]] +
                                        self.node_costs[seed[node_x]])
                    else:
                        r += 1
                        op1_defeat_num += 1
                        seed[node_x], pool[node_y] = pool[node_y], seed[node_x]
                else:
                    # Operation 2: low-cost nodes
                    # Find a node pair that satisfies the conditions
                    found = False
                    if not seed or not pool:
                        continue
                    for _ in range(100):  # Try at most 100 times
                        node_x = self._rng.randint(max(0, int(len(seed) / 2)), max(0, len(seed) - 1))
                        node_y = self._rng.randint(0, len(pool) - 1)

                        if (self.node_costs[pool[node_y]] - self.node_costs[seed[node_x]] < budget - current_budget
                            and pool[node_y] not in seed):
                            found = True
                            break

                    if not found:
                        continue

                    seed[node_x], pool[node_y] = pool[node_y], seed[node_x]
                    seed_prime_spread = self._fitness_function(set(seed))

                    if seed_prime_spread > seed_spread:
                        r = 0
                        op2_success_num += 1
                        current_budget = (current_budget -
                                        self.node_costs[pool[node_y]] +
                                        self.node_costs[seed[node_x]])
                    else:
                        r += 1
                        op2_defeat_num += 1
                        seed[node_x], pool[node_y] = pool[node_y], seed[node_x]

            # Perform cost check after successfully searching 10 nodes
            if op1_success_num + op2_success_num - old_success_num > 10:
                current_budget = sum(self.node_costs[node] for node in seed)
                min_node_budget = self._low_bound_cost(pool)
                self._rng.shuffle(pool)

                for node in pool:
                    if budget - current_budget < min_node_budget:
                        break
                    if node not in seed and self.node_costs[node] < budget - current_budget:
                        seed.append(node)
                        current_budget += self.node_costs[node]

                old_success_num = op1_success_num + op2_success_num

            # Update temperature: ensure temperature strictly decreases each outer iteration to avoid infinite loops at local optima
            decrement = theta * max(1.0, math.log(r + 1))
            t_t = min(t_t - decrement, t_t * 0.99)

            # Update operation probability
            total_1 = op1_success_num + op1_defeat_num
            total_2 = op2_success_num + op2_defeat_num
            op_1 = (op1_success_num / total_1 + 0.0001) if total_1 > 0 else 0.0001
            op_2 = (op2_success_num / total_2 + 0.0001) if total_2 > 0 else 0.0001
            op = op_1 / (op_1 + op_2)

        # Final cost check
        current_budget = sum(self.node_costs[node] for node in seed)
        min_node_budget = self._low_bound_cost(pool)
        self._rng.shuffle(pool)

        for node in pool:
            if budget - current_budget < min_node_budget:
                break
            if node not in seed and self.node_costs[node] < budget - current_budget:
                seed.append(node)
                current_budget += self.node_costs[node]

        return seed

    def _cost_greedy(self, node_dict: Dict[int, float], budget: float) -> Set[int]:
        """Cost-greedy selection

        cost_greedy
        """
        node_list = [(node, influence / self.node_costs[node])
                     for node, influence in node_dict.items()]
        node_list.sort(key=lambda x: x[1], reverse=True)

        seed = set()
        remaining_budget = budget

        for node, _ in node_list:
            if self.node_costs[node] < remaining_budget:
                seed.add(node)
                remaining_budget -= self.node_costs[node]

            if remaining_budget < 1:
                break

        return seed

    def run(self, k: int, **kwargs) -> Set[int]:
        """Run the SADPEAAlgorithm algorithm

        Two-stage algorithm execution flow:
            1. Evolutionary algorithm stage: mutation and crossover of dual-probability pools
            2. Simulated annealing stage: adaptive temperature adjustment optimization

        This is a budget-constrained influence maximization algorithm that computes the budget internally.
        Budget = k * average node cost

        Args:
            k: Number of seed nodes.
            **kwargs: Extra parameters (currently unused, kept for compatibility with the parent class call interface).

        Returns:
            Set[int]: Set of selected seed nodes.

        Example:
            >>> algo = SADPEAAlgorithm(graph, pop_size=20, max_iter=50)
            >>> seeds = algo.run(k=10)
            >>> print(f"Selected {len(seeds)} seed nodes")
        """
        n = self.graph.num_nodes
        if k <= 0 or n <= 0:
            self.seeds = []
            return set()
        k = min(k, n)

        # Automatically compute budget: k * average node cost
        if not self.node_costs:
            raise ValueError("node_costs must not be empty")
        avg_cost = sum(self.node_costs.values()) / len(self.node_costs)
        budget = k * avg_cost

        # Stage 1: Evolutionary algorithm
        pool_2_set = self._evolution_stage(budget)

        # Stage 2: Simulated annealing
        # Greedy initialization using influence evaluation
        seed = self._cost_greedy(self.node_influence, budget)

        # Adaptive simulated annealing optimization
        seed_list = self._adaptive_simulated_annealing(budget, seed, pool_2_set)

        # Ensure exactly min(k, n) distinct seed nodes are returned
        selected = set(seed_list)
        ordered = [node for node in self.pool_list if node in selected]
        for node in seed_list:
            if node in selected and node not in ordered:
                ordered.append(node)
        if len(ordered) > k:
            ordered = ordered[:k]
        elif len(ordered) < k:
            for node in self.pool_list:
                if node not in ordered:
                    ordered.append(node)
                if len(ordered) >= k:
                    break

        # Save the seed node set and return
        self.seeds = ordered
        return set(ordered)
