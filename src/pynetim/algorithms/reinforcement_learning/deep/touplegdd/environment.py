"""ToupleGDD training and evaluation environment."""

import random
from typing import List, Optional, Set, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ....graph import IMGraph


class IMEnvironment:
    """Influence maximization reinforcement learning environment.

    Used for training deep learning influence maximization algorithms, providing
    state management and reward computation.

    Attributes:
        graph: Input graph object.
        budget: Seed node budget.
        method: Reward computation method, supports 'MC' (Monte Carlo) or 'RR' (Reverse Reachable).
        state: Current state vector, 1 means selected, 0 means not selected.
    """

    def __init__(
        self,
        graph: 'IMGraph',
        budget: int,
        method: str = 'RR',
        num_trials: int = 10000
    ):
        """Initialize the environment.

        Args:
            graph: Input graph object.
            budget: Seed node budget.
            method: Reward computation method, supports 'MC' or 'RR', defaults to 'RR'.
            num_trials: Number of Monte Carlo simulation rounds or RR sets, defaults to 10000.
        """
        self.graph = graph
        self.budget = budget
        self.method = method
        self.num_trials = num_trials

        self.state: List[int] = []
        self.prev_inf: float = 0.0
        self.states: List[List[int]] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []

        self._rr_sets: List[List[int]] = []

    def reset(self):
        """Reset the environment state."""
        self.state = [0] * self.graph.num_nodes
        self.prev_inf = 0.0
        self.states = []
        self.actions = []
        self.rewards = []

        if self.method == 'RR':
            self._rr_sets = self._generate_rr_sets()

    def _generate_rr_sets(self) -> List[List[int]]:
        """Generate reverse reachable sets (implemented in C++).

        Returns:
            List[List[int]]: List of RR sets.
        """
        from pynetim.utils import generate_rr_sets
        return generate_rr_sets(self.graph, self.num_trials, model='IC')

    def _compute_influence_mc(self, seeds: List[int]) -> float:
        """Compute influence using the Monte Carlo method (using the C++ diffusion model).

        Args:
            seeds: List of seed nodes.

        Returns:
            float: Estimated influence value.
        """
        from pynetim.diffusion_model import IndependentCascadeModel

        model = IndependentCascadeModel(self.graph, set(seeds))
        return model.run_monte_carlo_diffusion(self.num_trials, use_multithread=True, num_threads=4)

    def _compute_influence_rr(self, seeds: List[int]) -> float:
        """Compute influence using the reverse reachable method.

        Args:
            seeds: List of seed nodes.

        Returns:
            float: Estimated influence value.
        """
        seeds_set = set(seeds)
        if not self._rr_sets:
            return 0.0
        covered = sum(1 for rr_set in self._rr_sets if seeds_set & set(rr_set))
        return covered / len(self._rr_sets) * self.graph.num_nodes

    def compute_reward(self, seeds: List[int]) -> float:
        """Compute the reward value.

        Args:
            seeds: List of current seed nodes.

        Returns:
            float: Reward value (marginal influence gain).
        """
        if self.method == 'MC':
            influence = self._compute_influence_mc(seeds)
        elif self.method == 'RR':
            influence = self._compute_influence_rr(seeds)
        else:
            raise ValueError(f"Unsupported method: {self.method}")

        reward = influence - self.prev_inf
        self.prev_inf = influence
        return reward

    def step(self, node: int) -> tuple:
        """Execute one action step.

        Args:
            node: Selected node.

        Returns:
            tuple: (reward, done) reward value and whether the episode has ended.
        """
        if self.state[node] == 1:
            return 0.0, False

        self.states.append(self.state.copy())
        self.actions.append(node)
        self.state[node] = 1

        done = len(self.actions) >= self.budget
        reward = self.compute_reward(self.actions)
        self.rewards.append(reward)

        return reward, done

    def get_state(self) -> List[int]:
        """Get the current state.

        Returns:
            List[int]: State vector.
        """
        return self.state.copy()

    def get_selected_nodes(self) -> List[int]:
        """Get the list of selected nodes.

        Returns:
            List[int]: List of selected nodes.
        """
        return self.actions.copy()
