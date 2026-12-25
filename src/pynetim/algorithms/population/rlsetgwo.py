"""
RLSetGWOAlgorithm: Reinforcement learning-based Grey Wolf Optimizer algorithm

Paper: Roayaei, M. Using Reinforcement Learning to Boost Grey Wolf Optimizer for
      Influence Maximization in Social Networks. SN COMPUT. SCI. 7, 184 (2026).
      https://doi.org/10.1007/s42979-026-04770-7

Algorithm features:
- Deep Q-Network (DQN) selects optimization operations
- Three-leader mechanism of Grey Wolf Optimizer (GWO)
- Set encoding for improved efficiency
- 9 operation strategies

Example:
    >>> from pynetim import IMGraph
    >>> from pynetim.algorithms.population import RLSetGWOAlgorithm
    >>>
    >>> graph = IMGraph(edges, weights=0.3)
    >>> algo = RLSetGWOAlgorithm(graph, pop_size=20, max_iter=50, diffusion_model='IC')
    >>> seeds = algo.run(k=10)
"""

from __future__ import annotations

import random
import math
from typing import Set, List, Optional, TYPE_CHECKING
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from .base_population import BasePopulationAlgorithm

if TYPE_CHECKING:
    from ...graph import IMGraph


class DQNetwork(nn.Module):
    """Deep Q-Network.

    Used to select optimization operation strategies.
    """

    def __init__(self, state_size: int, action_size: int, hidden_size: int = 24):
        super(DQNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, action_size)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass, outputting the Q value for each optimization operation.

        Args:
            state: State feature vector.

        Returns:
            torch.Tensor: Q values for each action.
        """
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)


class RLSetGWOAlgorithm(BasePopulationAlgorithm):
    """Reinforcement learning-based Grey Wolf Optimizer influence maximization algorithm.

    Combines a deep Q-network with the Grey Wolf Optimizer algorithm to select the
    optimal optimization operation through reinforcement learning.

    This algorithm uses a population evolution mechanism, maintaining three leaders
    (α, β, δ wolves), and selects one of 9 optimization operations via the DQN
    network to update population individuals.

    Attributes:
        pop_size: Population size
        max_iter: Maximum number of iterations
        epsilon: Exploration rate
        epsilon_min: Minimum exploration rate
        epsilon_decay: Exploration rate decay
        gamma: Discount factor
        learning_rate: Learning rate
        batch_size: Batch size
        memory_size: Replay buffer size
        convergence_limit: Convergence threshold
        mc_rounds: Number of Monte Carlo simulation rounds
        device: Compute device

    Example:
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = RLSetGWOAlgorithm(graph, pop_size=20, max_iter=50, diffusion_model='IC')
        >>> seeds = algo.run(k=10)

    References:
        Roayaei, M. (2026). Using Reinforcement Learning to Boost Grey Wolf Optimizer
        for Influence Maximization in Social Networks. SN Computer Science, 7, 184.
        https://doi.org/10.1007/s42979-026-04770-7
    """

    def __init__(
        self,
        graph: 'IMGraph',
        pop_size: int = 20,
        max_iter: int = 50,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        gamma: float = 0.95,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        memory_size: int = 2500,
        convergence_limit: int = 30,
        mc_rounds: int = 100,
        pretrained: bool = False,
        weights_path: Optional[str] = None,
        device: str = 'auto',
        diffusion_model: str = 'IC',
        random_seed: Optional[int] = None
    ):
        """Initialize the RLSetGWOAlgorithm algorithm.

        Args:
            graph: Input graph object
            pop_size: Population size, defaults to 20
            max_iter: Maximum number of iterations, defaults to 50
            epsilon: Initial exploration rate, defaults to 1.0
            epsilon_min: Minimum exploration rate, defaults to 0.01
            epsilon_decay: Exploration rate decay, defaults to 0.995
            gamma: Discount factor, defaults to 0.95
            learning_rate: Learning rate, defaults to 0.001
            batch_size: Batch size, defaults to 32
            memory_size: Replay buffer size, defaults to 2500
            convergence_limit: Convergence threshold, defaults to 30
            mc_rounds: Number of Monte Carlo simulation rounds, defaults to 100
            pretrained: Whether to use pretrained weights (not yet supported)
            weights_path: Local weights path
            device: Compute device
            diffusion_model: Diffusion model, supports 'IC' or 'LT'
            random_seed: Random seed, defaults to None
        """
        if isinstance(pop_size, bool) or not isinstance(pop_size, int) or pop_size < 1:
            raise ValueError("pop_size must be a positive integer")
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if isinstance(mc_rounds, bool) or not isinstance(mc_rounds, int) or mc_rounds < 1:
            raise ValueError("mc_rounds must be a positive integer")
        if isinstance(memory_size, bool) or not isinstance(memory_size, int) or memory_size < 1:
            raise ValueError("memory_size must be a positive integer")
        if isinstance(convergence_limit, bool) or not isinstance(convergence_limit, int) or convergence_limit < 1:
            raise ValueError("convergence_limit must be a positive integer")
        if not 0 <= epsilon <= 1 or not 0 <= epsilon_min <= 1:
            raise ValueError("epsilon and epsilon_min must be within [0, 1]")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be within (0, 1]")
        if not 0 <= gamma <= 1 or learning_rate <= 0:
            raise ValueError("gamma must be within [0, 1], learning_rate must be positive")
        if random_seed is not None and (
            isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0
        ):
            raise ValueError("random_seed must be a non-negative integer or None")

        super().__init__(graph, pop_size, max_iter, diffusion_model, mc_rounds)

        self.epsilon = epsilon
        self._initial_epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.convergence_limit = convergence_limit
        self.pretrained = pretrained
        self.weights_path = weights_path
        self._random_seed = random_seed
        self._rng = random.Random(random_seed)

        self.device = self._get_device(device)

        self.num_nodes = graph.num_nodes
        self.num_actions = 9

        self.state_size = self.num_nodes * 4

        if self.num_nodes > 0:
            if random_seed is not None:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(random_seed)
                    self._init_dqn()
            else:
                self._init_dqn()
        else:
            self.model = None
            self.optimizer = None
            self.criterion = None

        self.memory = deque(maxlen=memory_size)

        self.population_sets = None
        self.leaders = None
        self.leader_sets = None
        self.leader_scores = None

    def _evaluate_fitness(self, individual) -> float:
        if not individual or len(individual) == 0:
            return 0.0
        sim_seed = (
            self._rng.randrange(0, 2**31 - 1)
            if self._random_seed is not None
            else None
        )
        model = self.diffusion_model(self.graph, individual)
        return model.run_monte_carlo_diffusion(self.mc_rounds, random_seed=sim_seed)

    def _get_device(self, device: str) -> torch.device:
        """Get the compute device.

        Args:
            device: Device string, supports 'auto', 'cpu', 'cuda'.

        Returns:
            torch.device: Compute device object.
        """
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(device)

    def _init_dqn(self):
        """Initialize the DQN network."""
        self.model = DQNetwork(self.state_size, self.num_actions).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()

    def run(self, k: int) -> Set[int]:
        """Run the RLSetGWOAlgorithm algorithm.

        Args:
            k: Number of seed nodes

        Returns:
            Set[int]: Set of selected seed nodes
        """
        if k <= 0 or self.num_nodes <= 0:
            self.seeds = []
            return set()
        k = min(k, self.num_nodes)
        self.epsilon = self._initial_epsilon
        if hasattr(self, '_old_best_score'):
            del self._old_best_score
        if hasattr(self, '_convergence_counter'):
            del self._convergence_counter
        self._init_population(k)

        for iteration in range(self.max_iter):
            self._evolution_step(k)

            if self._check_convergence():
                break

        self.seeds = list(self.leader_sets[0])
        self.best_individual = self.leader_sets[0]
        self.best_fitness = self.leader_scores[0]
        return set(self.seeds)

    def _init_population(self, k: int):
        """Initialize the population.

        Args:
            k: Number of seed nodes
        """
        self.population = np.zeros((self.pop_size, self.num_nodes), dtype=np.float32)
        self.population_sets = []
        self.population_fitness = []

        k = min(k, self.num_nodes)
        for i in range(self.pop_size):
            selected = self._rng.sample(range(self.num_nodes), k)
            for idx in selected:
                self.population[i][idx] = 1
            self.population_sets.append(set(selected))

        self._init_leaders()

    def _init_leaders(self):
        """Initialize the three leaders."""
        self.leaders = np.zeros((3, self.num_nodes), dtype=np.float32)
        self.leader_sets = [None, None, None]
        self.leader_scores = [-1, -1, -1]

        for i in range(self.pop_size):
            fitness = self._evaluate_fitness(self.population_sets[i])
            self.population_fitness.append(fitness)
            self._update_leaders(i, fitness)

    def _update_leaders(self, pop_idx: int, fitness: float):
        """Update the leaders.

        Args:
            pop_idx: Population index
            fitness: Fitness value
        """
        if fitness > self.leader_scores[0]:
            self.leader_scores[0] = fitness
            self.leaders[0] = self.population[pop_idx].copy()
            self.leader_sets[0] = self.population_sets[pop_idx].copy()
        elif fitness > self.leader_scores[1]:
            self.leader_scores[1] = fitness
            self.leaders[1] = self.population[pop_idx].copy()
            self.leader_sets[1] = self.population_sets[pop_idx].copy()
        elif fitness > self.leader_scores[2]:
            self.leader_scores[2] = fitness
            self.leaders[2] = self.population[pop_idx].copy()
            self.leader_sets[2] = self.population_sets[pop_idx].copy()

        if self.leader_scores[1] == -1:
            self.leader_scores[1] = self.leader_scores[0]
            self.leaders[1] = self.leaders[0].copy()
            self.leader_sets[1] = self.leader_sets[0].copy()

        if self.leader_scores[2] == -1:
            self.leader_scores[2] = self.leader_scores[0]
            self.leaders[2] = self.leaders[0].copy()
            self.leader_sets[2] = self.leader_sets[0].copy()

    def _evolution_step(self, k: int):
        """Perform one evolution step.

        Args:
            k: Number of seed nodes
        """
        states = []
        actions = []
        rewards = []
        next_states = []

        for i in range(self.pop_size):
            state = self._get_state(i)
            action = self._select_action(state)

            old_fitness = self.population_fitness[i]

            self._apply_action(i, action, k)

            new_fitness = self._evaluate_fitness(self.population_sets[i])
            self.population_fitness[i] = new_fitness

            reward = 2 if new_fitness > old_fitness else -1

            next_state = self._get_state(i)

            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)

            self._update_leaders(i, new_fitness)

        self._train_dqn(states, actions, rewards, next_states)

    def _get_state(self, pop_idx: int) -> torch.Tensor:
        """Get the state.

        Args:
            pop_idx: Population index

        Returns:
            torch.Tensor: State vector
        """
        state = np.concatenate([
            self.population[pop_idx],
            self.leaders[0],
            self.leaders[1],
            self.leaders[2]
        ])
        return torch.FloatTensor(state).to(self.device)

    def _select_action(self, state: torch.Tensor) -> int:
        """Select an action.

        Args:
            state: State vector

        Returns:
            int: Action index
        """
        if self._rng.random() < self.epsilon:
            return self._rng.randint(0, self.num_actions - 1)

        with torch.no_grad():
            q_values = self.model(state)
            return q_values.argmax().item()

    def _apply_action(self, pop_idx: int, action: int, k: int):
        """Apply an action.

        Args:
            pop_idx: Population index
            action: Action index
            k: Number of seed nodes
        """
        if action == 0:
            self.population_sets[pop_idx] = self._set_explore(
                self.population_sets[pop_idx], 0.2
            )
        elif action == 1:
            self.population_sets[pop_idx] = self._set_exploit(
                self.population_sets[pop_idx], 0.2
            )
        elif action == 2:
            selected = self._rng.sample(range(self.num_nodes), k)
            self.population_sets[pop_idx] = set(selected)
        elif action == 3:
            partner = self._rng.randint(0, 2)
            self.population_sets[pop_idx] = self._crossover(
                self.population_sets[pop_idx], self.leader_sets[partner]
            )
        elif action == 4:
            self.population_sets[pop_idx] = self._mutation(
                self.population_sets[pop_idx]
            )
        elif action == 5:
            self.population_sets[pop_idx] = self._pair_swap(
                self.population_sets[pop_idx]
            )
        elif action == 6:
            self.population_sets[pop_idx] = self._insertion(
                self.population_sets[pop_idx]
            )
        elif action == 7:
            self.population_sets[pop_idx] = self._inversion(
                self.population_sets[pop_idx]
            )
        elif action == 8:
            self.population_sets[pop_idx] = self._displace(
                self.population_sets[pop_idx]
            )

        self._update_population_vector(pop_idx)

    def _set_explore(self, wolf_set: Set[int], extent: float) -> Set[int]:
        """Set exploration operation."""
        leaders_union = set().union(*self.leader_sets)
        all_nodes = set(range(self.num_nodes))
        new_items = all_nodes - wolf_set - leaders_union
        old_items = wolf_set & leaders_union

        D = len(wolf_set - leaders_union)
        selected_num = min(
            abs(math.ceil(extent * D)),
            len(old_items),
            len(new_items)
        )

        if selected_num > 0 and old_items and new_items:
            wolf_set -= set(self._rng.sample(list(old_items), selected_num))
            wolf_set |= set(self._rng.sample(list(new_items), selected_num))

        return wolf_set

    def _set_exploit(self, wolf_set: Set[int], extent: float) -> Set[int]:
        """Set exploitation operation."""
        leaders_union = set().union(*self.leader_sets)
        new_items = leaders_union - wolf_set
        old_items = wolf_set - leaders_union

        D = len(old_items)
        selected_num = min(
            abs(math.ceil(extent * D)),
            len(old_items),
            len(new_items)
        )

        if selected_num > 0 and old_items and new_items:
            wolf_set -= set(self._rng.sample(list(old_items), selected_num))
            wolf_set |= set(self._rng.sample(list(new_items), selected_num))

        return wolf_set

    def _crossover(self, wolf_set: Set[int], partner_set: Set[int]) -> Set[int]:
        """Crossover operation: preserve common nodes and randomly fill to k from the differing nodes of both sides."""
        common = wolf_set & partner_set
        diff = (wolf_set ^ partner_set)

        k = len(wolf_set)
        new_set = common.copy()

        remaining = k - len(new_set)
        if remaining > 0 and diff:
            new_set |= set(self._rng.sample(list(diff), min(remaining, len(diff))))
        if len(new_set) < k:
            remaining_nodes = set(range(self.num_nodes)) - new_set
            if remaining_nodes:
                new_set |= set(self._rng.sample(list(remaining_nodes), min(k - len(new_set), len(remaining_nodes))))

        return new_set

    def _mutation(self, wolf_set: Set[int]) -> Set[int]:
        """Mutation operation."""
        new_set = wolf_set.copy()
        all_nodes = set(range(self.num_nodes))
        available = all_nodes - wolf_set

        if wolf_set and available:
            remove_node = self._rng.choice(list(wolf_set))
            add_node = self._rng.choice(list(available))
            new_set.remove(remove_node)
            new_set.add(add_node)

        return new_set

    def _pair_swap(self, wolf_set: Set[int]) -> Set[int]:
        """Swap operation."""
        return self._mutation(wolf_set)

    def _insertion(self, wolf_set: Set[int]) -> Set[int]:
        """Insertion operation."""
        return self._mutation(wolf_set)

    def _inversion(self, wolf_set: Set[int]) -> Set[int]:
        """Inversion operation."""
        return self._mutation(wolf_set)

    def _displace(self, wolf_set: Set[int]) -> Set[int]:
        """Displacement operation."""
        return self._mutation(wolf_set)

    def _update_population_vector(self, pop_idx: int):
        """Update the population vector representation."""
        self.population[pop_idx] = np.zeros(self.num_nodes, dtype=np.float32)
        for node in self.population_sets[pop_idx]:
            self.population[pop_idx][node] = 1

    def _train_dqn(
        self,
        states: List[torch.Tensor],
        actions: List[int],
        rewards: List[float],
        next_states: List[torch.Tensor]
    ):
        """Train the DQN network.

        Args:
            states: List of states
            actions: List of actions
            rewards: List of rewards
            next_states: List of next states
        """
        states = torch.stack(states)
        next_states = torch.stack(next_states)

        current_q_values = self.model(states)

        with torch.no_grad():
            next_q_values = self.model(next_states)
            max_next_q = next_q_values.max(dim=1)[0]
            target_q_values = torch.tensor(
                rewards, dtype=torch.float32, device=self.device
            ) + self.gamma * max_next_q

        actions_tensor = torch.tensor(actions, dtype=torch.long, device=self.device)
        selected_q_values = current_q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
        loss = self.criterion(selected_q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def _check_convergence(self) -> bool:
        """Check whether convergence has been reached.

        Returns:
            bool: Whether converged
        """
        if not hasattr(self, '_old_best_score'):
            self._old_best_score = self.leader_scores[0]
            self._convergence_counter = 0
            return False

        if self.leader_scores[0] == self._old_best_score:
            self._convergence_counter += 1
        else:
            self._convergence_counter = 0
            self._old_best_score = self.leader_scores[0]

        return self._convergence_counter >= self.convergence_limit
