"""CoreQ: Q-learning influence maximization algorithm guided by K-core hierarchies."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, TYPE_CHECKING

import numpy as np

from ...graph import IMGraph, compute_k_shell_values
from .base_rl import BaseRLAlgorithm

if TYPE_CHECKING:
    from ...graph import IMGraph


class CoreQAlgorithm(BaseRLAlgorithm):
    """Q-learning influence maximization algorithm guided by K-core hierarchies.

    Combines K-core decomposition and reinforcement learning for seed node
    selection, using maximum likelihood estimation to select the candidate seed set.

    Algorithm framework:
        1. K-core decomposition: identify the network core hierarchy
        2. Candidate set generation: screen candidate seeds based on maximum likelihood estimation
        3. Q-learning optimization: iteratively optimize the seed selection strategy through reinforcement learning

    Differences from TCQAlgorithm:
        - CoreQ: traditional IM, maximum likelihood candidate selection
        - TCQ: Targeted IM, target node screening

    Attributes:
        n_candidates: Candidate set size
        episodes: Number of Q-learning training episodes

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms.reinforcement_learning import CoreQAlgorithm
        >>>
        >>> # Create a graph
        >>> edges = [(0, 1, 0.1), (0, 2, 0.15), (1, 2, 0.2)]
        >>> graph = IMGraph(edges, directed=True)
        >>>
        >>> # Initialize the algorithm
        >>> algo = CoreQAlgorithm(
        ...     graph,
        ...     n_candidates=60,   # Candidate set size
        ...     episodes=200,      # Number of training episodes
        ...     random_seed=42
        ... )
        >>>
        >>> # Run the algorithm
        >>> seeds = algo.run(k=10)
        >>> print(f"Seed nodes: {seeds}")

    References:
        Ahmad, W., & Wang, B. (2025). A learning-based influence maximization
        framework for complex networks via K-core hierarchies and reinforcement
        learning. Expert Systems with Applications, 259, 125393.
    """

    def __init__(
        self,
        graph: IMGraph,
        n_candidates: int = 60,
        episodes: int = 200,
        random_seed: Optional[int] = None,
        **kwargs
    ):
        """Initialize the CoreQ algorithm.

        Args:
            graph: IMGraph graph object.
            n_candidates: Candidate set size, defaults to 60.
            episodes: Number of Q-learning training episodes, defaults to 200.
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
        self._rng = random.Random(random_seed)

        self._k_core: Dict[int, int] = {}
        self._candidate_set: List[int] = []
        self.q_table: Optional[np.ndarray] = None

    def _compute_k_core(self) -> Dict[int, int]:
        """Compute the K-shell decomposition.

        Returns:
            Dict[int, int]: Mapping from node to K-shell value.
        """
        return compute_k_shell_values(self.graph)

    def _compute_likelihood_score(self, node: int) -> float:
        """Compute the maximum likelihood score of a node.

        Based on the paper's formula: Sc(w) = Σ(1 - p_uw)
        where p_uw is the probability that neighbor u activates node w.

        The higher the score, the more likely the node can influence the entire network.

        Args:
            node: Node ID.

        Returns:
            float: Maximum likelihood score.
        """
        in_neighbors = self.graph.in_neighbors(node)
        if not in_neighbors:
            return 0.0

        score = 0.0
        for u in in_neighbors:
            p_uw = self.graph.get_edge_weight(u, node)
            score += (1 - p_uw)

        return score

    def _get_candidate_seeds(self) -> List[int]:
        """Select the candidate seed set based on maximum likelihood estimation.

        Computes the likelihood score of each node and selects the n_candidates
        nodes with the highest scores.

        Returns:
            List[int]: List of candidate seed nodes.
        """
        nodes = list(range(self.graph.num_nodes))

        node_scores = []
        for node in nodes:
            score = self._compute_likelihood_score(node)
            k_core = self._k_core.get(node, 0)
            node_scores.append((node, score, k_core))

        node_scores.sort(key=lambda x: (x[2], x[1]), reverse=True)

        candidates = [node for node, _, _ in node_scores[:self.n_candidates]]

        return candidates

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

    def _compute_activation_probability(self, node: int, seed_set: Set[int]) -> float:
        """Compute the probability of a node being activated.

        P(w) = 1 - (1 - p_vw)^r
        where p_vw is the edge weight and r is the number of neighbors in the seed set.

        Args:
            node: Target node.
            seed_set: Set of seed nodes.

        Returns:
            float: Activation probability.
        """
        neighbors = set(self.graph.in_neighbors(node))
        seed_neighbors = neighbors & seed_set

        if not seed_neighbors:
            return 0.0

        prob_not_activated = 1.0
        for u in seed_neighbors:
            p_uw = self.graph.get_edge_weight(u, node)
            prob_not_activated *= (1 - p_uw)

        return 1 - prob_not_activated

    def _compute_sigma(self, seed_set: Set[int]) -> float:
        """Compute the influence spread of a seed set (approximate).

        Uses a surrogate function to approximate influence spread, avoiding
        Monte Carlo simulation.

        Args:
            seed_set: Set of seed nodes.

        Returns:
            float: Influence spread value.
        """
        gamma_s = set()
        for node in seed_set:
            gamma_s.update(self.graph.out_neighbors(node))

        gamma_s = gamma_s - seed_set

        sigma = len(seed_set) + sum(self._compute_activation_probability(node, seed_set)
                                    for node in gamma_s)

        return sigma

    def _argmax_q(self, q_table: np.ndarray, state: int, visited: Set[int],
                  candidate_set: List[int]) -> Optional[int]:
        """Select the action with the largest Q value.

        Args:
            q_table: Q table.
            state: Current state.
            visited: Set of visited nodes.
            candidate_set: List of candidate nodes.

        Returns:
            Optional[int]: Selected action index, or None if no action is available.
        """
        max_value = float('-inf')
        best_action = None

        for idx in range(len(candidate_set)):
            if candidate_set[idx] not in visited:
                if q_table[state, idx] > max_value:
                    max_value = q_table[state, idx]
                    best_action = idx

        return best_action

    def _max_q(self, q_table: np.ndarray, action: int, visited: Set[int],
               candidate_set: List[int]) -> float:
        """Get the maximum Q value of the next state.

        Args:
            q_table: Q table.
            action: Current action.
            visited: Set of visited nodes.
            candidate_set: List of candidate nodes.

        Returns:
            float: Maximum Q value.
        """
        max_value = 0.0
        for idx, value in enumerate(q_table[action, :]):
            if candidate_set[idx] not in visited and value > max_value:
                max_value = value
        return max_value

    def run(self, k: int, **kwargs) -> Set[int]:
        """Run the CoreQ algorithm.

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
        self._candidate_set = self._get_candidate_seeds()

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
