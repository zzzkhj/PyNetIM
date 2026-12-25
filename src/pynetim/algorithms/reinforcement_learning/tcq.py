"""
TCQ: Targeted Core-based Q-learning framework

K-core-Guided Adaptive Learning and Policy Optimization for
Targeted Influence Maximization in Complex Networks

Copyright (c) 2025 Waseem Ahmad, Bang Wang

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Original repository: https://github.com/User2021-ai/TCQ

Paper: K-core-Guided Adaptive Learning and Policy Optimization for
       Targeted Influence Maximization in Complex Networks
Journal: Neurocomputing, 2025
DOI: https://doi.org/10.1016/j.neucom.2025.131612

Modified by: PyNetIM Team for integration into PyNetIM
"""

from __future__ import annotations

import heapq
import random
from typing import Dict, List, Optional, Set, TYPE_CHECKING

import numpy as np

from ...graph import IMGraph, compute_k_shell_values
from .base_rl import BaseRLAlgorithm

if TYPE_CHECKING:
    from ...graph import IMGraph


class TCQAlgorithm(BaseRLAlgorithm):
    """K-core-guided adaptive Q-learning influence maximization algorithm.

    Combines K-core decomposition and reinforcement learning for seed node selection.

    Algorithm framework:
        1. K-core decomposition: identify the network core hierarchy
        2. Candidate set generation: screen candidate seeds based on K-core and target nodes
        3. Q-learning optimization: iteratively optimize the seed selection strategy through reinforcement learning

    Attributes:
        n_candidates: Candidate set multiplier; candidate set size = n_candidates * k
        episodes: Number of Q-learning training episodes
        target_labels: Set of target node labels (optional)
        node_labels: Dictionary of node labels (optional)

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms.reinforcement_learning import TCQAlgorithm
        >>>
        >>> # Create a graph
        >>> edges = [(0, 1, 0.1), (0, 2, 0.15), (1, 2, 0.2)]
        >>> graph = IMGraph(edges, directed=True)
        >>>
        >>> # Initialize the algorithm
        >>> algo = TCQAlgorithm(
        ...     graph,
        ...     n_candidates=6,   # Candidate set multiplier
        ...     episodes=200,     # Number of training episodes
        ...     random_seed=42
        ... )
        >>>
        >>> # Run the algorithm
        >>> seeds = algo.run(k=10)
        >>> print(f"Seed nodes: {seeds}")

    References:
        Ahmad, W., & Wang, B. (2025). K-core-guided adaptive learning
        and policy optimization for targeted influence maximization
        in complex networks. Neurocomputing, 131612.
    """

    def __init__(
        self,
        graph: IMGraph,
        n_candidates: int = 6,
        episodes: int = 200,
        target_labels: Optional[Set[str]] = None,
        node_labels: Optional[Dict[int, str]] = None,
        random_seed: Optional[int] = None,
        **kwargs
    ):
        """Initialize the TCQ algorithm.

        Args:
            graph: IMGraph graph object.
            n_candidates: Candidate set multiplier; candidate set size = n_candidates * k, defaults to 6.
            episodes: Number of Q-learning training episodes, defaults to 200.
            target_labels: Set of target node labels; if None, all nodes are targets.
            node_labels: Dictionary of node labels {node_id: label}, used for targeted constrained IM.
            random_seed: Random seed for result reproducibility.
            **kwargs: Parameters passed to the parent class, including:
                - alpha: Learning rate, defaults to 0.1
                - gamma: Discount factor, defaults to 0.9
                - epsilon: Exploration rate, defaults to 0.5
                - diffusion_model: Diffusion model, defaults to 'IC'
                - mc_rounds: Number of Monte Carlo simulation rounds, defaults to 100
        """
        super().__init__(graph, **kwargs)

        self.n_candidates = max(1, n_candidates)
        self.episodes = episodes
        self.target_labels = target_labels
        self.node_labels = node_labels or {}
        self._rng = random.Random(random_seed)

        self._k_core = None
        self._candidate_set = None
        self._l_values = None

    def _compute_k_core(self) -> Dict[int, int]:
        """Compute the K-shell decomposition.

        Returns:
            Dict[int, int]: Mapping from node to K-shell value.
        """
        return compute_k_shell_values(self.graph)

    def _get_candidate_seeds(self, k: int) -> List[int]:
        """Get the candidate seed set.

        Screens candidate seeds based on K-core and target nodes.

        Args:
            k: Number of seed nodes.

        Returns:
            List[int]: List of candidate seed nodes.
        """
        k_core = self._k_core
        degree_dict = {node: self.graph.degree(node) for node in range(self.graph.num_nodes)}

        target_set = self.target_labels
        l_values = {}

        for node in range(self.graph.num_nodes):
            neighbors = self.graph.out_neighbors(node)
            neighbors_smaller = [n for n in neighbors if k_core[n] <= k_core[node]]

            if target_set is not None and self.node_labels:
                count = sum(1 for n in neighbors_smaller
                           if self.node_labels.get(n) in target_set)
            else:
                count = len(neighbors_smaller)

            degree = degree_dict[node]
            l_values[node] = count * (1 - 1 / degree) if neighbors_smaller and degree else -1

        top_k = self.n_candidates * k + 1 if self.n_candidates == 1 else self.n_candidates * k
        top_k = min(top_k, self.graph.num_nodes)
        top_nodes = heapq.nlargest(top_k, l_values, key=l_values.get)

        self._l_values = l_values
        return top_nodes

    def _compute_activation_probability(self, node: int, seed_set: Set[int]) -> float:
        """Compute the probability of a node being activated.

        P(w) = 1 - (1 - 1/d)^r
        where d is the node degree and r is the number of neighbors in the seed set.

        Args:
            node: Target node.
            seed_set: Set of seed nodes.

        Returns:
            float: Activation probability.
        """
        if self.target_labels is not None and self.node_labels:
            if self.node_labels.get(node) not in self.target_labels:
                return 0.0

        neighbors = set(self.graph.in_neighbors(node))
        r_v = len(neighbors & seed_set)
        degree = self.graph.degree(node)

        return (1 - (1 - 1 / degree) ** r_v) if degree and r_v > 0 else 0.0

    def _compute_sigma(self, seed_set: Set[int]) -> float:
        """Compute the influence spread of a seed set.

        Args:
            seed_set: Set of seed nodes.

        Returns:
            float: Influence spread value.
        """
        gamma_s = set()
        for node in seed_set:
            gamma_s.update(self.graph.out_neighbors(node))

        gamma_s = gamma_s - seed_set

        sigma = sum(self._compute_activation_probability(node, seed_set)
                   for node in gamma_s)

        return sigma

    def _argmax_q(self, q_table: np.ndarray, state: int, visited: Set[int],
                  candidate_set: List[int]) -> Optional[int]:
        """Select the action with the largest Q value.

        Args:
            q_table: Q table.
            state: Current state.
            visited: Set of visited nodes.
            candidate_set: Candidate set.

        Returns:
            Optional[int]: Selected action index, or None if no valid action exists.
        """
        visited_indices = {candidate_set.index(node) for node in visited if node in candidate_set}
        valid_actions = [i for i in range(q_table.shape[1]) if i not in visited_indices]

        if not valid_actions:
            return None

        return valid_actions[np.argmax(q_table[state, valid_actions])]

    def _max_q(self, q_table: np.ndarray, action: int, visited: Set[int],
               candidate_set: List[int]) -> float:
        """Get the maximum Q value.

        Args:
            q_table: Q table.
            action: Current action.
            visited: Set of visited nodes.
            candidate_set: Candidate set.

        Returns:
            float: Maximum Q value.
        """
        max_value = 0.0
        for idx, value in enumerate(q_table[action, :]):
            if candidate_set[idx] not in visited and value > max_value:
                max_value = value
        return max_value

    def _init_q_table(self) -> np.ndarray:
        """Initialize the Q table.

        Returns:
            np.ndarray: Initialized Q table.
        """
        m = len(self._candidate_set)
        q_table = np.zeros([m, m])
        if m == 0:
            return q_table

        for j in range(m):
            q_value = self._compute_sigma({self._candidate_set[j], self._candidate_set[0]})
            q_table[:, j] = q_value

        return q_table

    def run(self, k: int, **kwargs) -> Set[int]:
        """Run the TCQ algorithm.

        Args:
            k: Number of seed nodes.
            **kwargs: Extra parameters (currently unused, kept for compatibility with the parent class call interface).

        Returns:
            Set[int]: Set of selected seed nodes.
        """
        n = self.graph.num_nodes
        if k <= 0 or n <= 0:
            self.seeds = []
            return set()
        k = min(k, n)

        self._k_core = self._compute_k_core()
        self._candidate_set = self._get_candidate_seeds(k)

        if len(self._candidate_set) < k:
            self._candidate_set = list(range(n))
        self._candidate_set = list(dict.fromkeys(self._candidate_set))
        if not self._candidate_set:
            self._candidate_set = list(range(n))

        initial_state = 0
        m = len(self._candidate_set)

        q_table = self._init_q_table()

        for episode in range(self.episodes):
            state = initial_state
            visited = {self._candidate_set[state]}
            prev_sigma = 0

            for _ in range(k - 1):
                if self._rng.random() < self.epsilon:
                    possible_actions = [i for i in range(m)
                                       if self._candidate_set[i] not in visited]
                    if not possible_actions:
                        break
                    action = self._rng.choice(possible_actions)
                else:
                    action = self._argmax_q(q_table, state, visited, self._candidate_set)
                    if action is None:
                        break

                current_sigma = self._compute_sigma(visited | {self._candidate_set[action]})
                reward = current_sigma - prev_sigma
                prev_sigma = current_sigma

                max_q = self._max_q(q_table, action, visited | {self._candidate_set[action]},
                                   self._candidate_set)
                q_table[state, action] += self.alpha * (reward + self.gamma * max_q - q_table[state, action])

                state = action
                visited.add(self._candidate_set[state])

        selected_nodes = []
        state = initial_state
        selected_nodes.append(self._candidate_set[state])

        while len(selected_nodes) < k:
            action = self._argmax_q(q_table, state, set(selected_nodes), self._candidate_set)
            if action is None:
                break
            state = action
            selected_nodes.append(self._candidate_set[state])

        self.seeds = selected_nodes[:k]
        return set(selected_nodes[:k])
