"""Base module for reinforcement learning influence maximization algorithms."""

from __future__ import annotations

from typing import Set, TYPE_CHECKING

from ..base_algorithm import BaseAlgorithm

if TYPE_CHECKING:
    from ...graph import IMGraph


class BaseRLAlgorithm(BaseAlgorithm):
    """Base class for reinforcement learning influence maximization algorithms.

    Provides a foundational framework for reinforcement learning-based IM
    algorithms, including state management, action selection, and reward
    computation.

    Applicable algorithms:
        - Q-learning
        - Deep Q-Network (DQN)
        - Policy Gradient

    Attributes:
        alpha: Learning rate.
        gamma: Discount factor.
        epsilon: Exploration rate.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.algorithms import BaseRLAlgorithm
        >>>
        >>> class MyQLearning(BaseRLAlgorithm):
        ...     def run(self, k):
        ...         self._init_q_table()
        ...         for episode in range(self.episodes):
        ...             self._train_episode(k)
        ...         return self._select_seeds(k)
        ...
        >>> graph = IMGraph(edges, weights=0.3)
        >>> algo = MyQLearning(graph, alpha=0.1, gamma=0.9, epsilon=0.5)
        >>> seeds = algo.run(k=10)
    """

    def __init__(
        self,
        graph: 'IMGraph',
        alpha: float = 0.1,
        gamma: float = 0.9,
        epsilon: float = 0.5,
        diffusion_model: str = 'IC',
        mc_rounds: int = 100,
        **kwargs
    ):
        """Initialize the base reinforcement learning algorithm.

        Args:
            graph: Input graph object.
            alpha: Learning rate, defaults to 0.1.
            gamma: Discount factor, defaults to 0.9.
            epsilon: Exploration rate, defaults to 0.5.
            diffusion_model: Name of the diffusion model, supports 'IC' or 'LT', defaults to 'IC'.
            mc_rounds: Number of Monte Carlo simulation rounds, defaults to 100.
            **kwargs: Additional parameters passed to the parent class.
        """
        super().__init__(graph, diffusion_model, **kwargs)

        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.mc_rounds = mc_rounds

        self.q_table = None
        self.candidate_set = None

    def run(self, k: int) -> Set[int]:
        """Run the algorithm to select seed nodes.

        Subclasses must implement this method to define the specific reinforcement learning logic.

        Args:
            k: Number of seed nodes to select.

        Returns:
            Set[int]: Set of selected seed nodes.

        Raises:
            NotImplementedError: Raised when a subclass does not implement this method.
        """
        raise NotImplementedError

    def _init_q_table(self):
        """Initialize the Q table.

        Subclasses must implement this method to define the Q table initialization logic.

        Raises:
            NotImplementedError: Raised when a subclass does not implement this method.
        """
        raise NotImplementedError

    def _select_action(self, state, visited) -> int:
        """Select an action (node).

        Selects an action based on an epsilon-greedy strategy.

        Args:
            state: Current state.
            visited: Set of visited nodes.

        Returns:
            int: Selected action (node index).
        """
        raise NotImplementedError

    def _update_q_value(self, state, action, reward, next_state):
        """Update the Q value.

        Uses the Q-learning update rule:
        Q(s, a) = Q(s, a) + alpha * (reward + gamma * max(Q(s', a')) - Q(s, a))

        Args:
            state: Current state.
            action: Executed action.
            reward: Received reward.
            next_state: Next state.
        """
        raise NotImplementedError
