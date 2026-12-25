"""ToupleGDD and S2V-DQN model trainers."""

import os
import random
from collections import deque, namedtuple
from typing import List, Optional, TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_scatter import scatter_max
from tqdm import tqdm

from . import models
from .environment import IMEnvironment

if TYPE_CHECKING:
    from ....graph import IMGraph

Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'graph'))


class ReplayMemory:
    """Replay buffer.

    Stores and samples training experiences.
    """

    def __init__(self, capacity: int):
        """Initialize the buffer.

        Args:
            capacity: Maximum capacity of the buffer.
        """
        self.buffer = deque([], maxlen=capacity)

    def push(self, *args):
        """Add an experience."""
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int) -> List[Transition]:
        """Randomly sample a batch of experiences.

        Args:
            batch_size: Batch size.

        Returns:
            List[Transition]: List of sampled experiences.
        """
        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        return len(self.buffer)


class _BaseTrainer:
    """Base class for deep reinforcement learning trainers.

    Provides common training logic for ToupleGDD and S2V-DQN.

    Attributes:
        model: Neural network model.
        device: Compute device.
        gamma: Discount factor.
        n_steps: Number of steps for n-step Q-learning.
        memory: Replay buffer.
    """

    def __init__(
        self,
        model_type: str,
        device: str = 'auto',
        gamma: float = 0.99,
        n_steps: int = 1,
        memory_size: int = 10000,
        batch_size: int = 64,
        lr: float = 1e-4,
        double_dqn: bool = True,
        embed_dim: int = 50,
        reg_hidden: int = 32,
        T: int = 3,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 10000,
        pretrain_episodes: int = 1000,
        episodes_per_epoch: int = 10,
        eval_interval: int = 10,
        save_interval: int = 10,
        target_update_interval: int = 100,
        verbose: bool = True
    ):
        """Initialize the trainer.

        Args:
            model_type: Model type, supports 'Tripling' or 'S2V_DQN'.
            device: Compute device, supports 'auto', 'cpu', 'cuda'.
            gamma: Discount factor, defaults to 0.99.
            n_steps: Number of steps for n-step Q-learning, defaults to 1.
            memory_size: Replay buffer size, defaults to 10000.
            batch_size: Batch size, defaults to 64.
            lr: Learning rate, defaults to 1e-4.
            double_dqn: Whether to use Double DQN, defaults to True.
            embed_dim: Embedding dimension, defaults to 50.
            reg_hidden: Regression hidden layer dimension, defaults to 32.
            T: Number of GNN layers, defaults to 3.
            eps_start: Initial exploration rate, defaults to 1.0.
            eps_end: Final exploration rate, defaults to 0.05.
            eps_decay_steps: Number of exploration rate decay steps, defaults to 10000.
            pretrain_episodes: Number of pretraining episodes, defaults to 1000.
            episodes_per_epoch: Number of training episodes per epoch, defaults to 10.
            eval_interval: Evaluation interval, defaults to 10.
            save_interval: Save interval, defaults to 10.
            target_update_interval: Target network update interval, defaults to 100.
            verbose: Whether to show progress, defaults to True.
        """
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        self.model_type = model_type
        self.gamma = gamma
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.double_dqn = double_dqn
        self.embed_dim = embed_dim
        self.reg_hidden = reg_hidden
        self.T = T
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.pretrain_episodes = pretrain_episodes
        self.episodes_per_epoch = episodes_per_epoch
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.target_update_interval = target_update_interval
        self.verbose = verbose

        self.memory = ReplayMemory(memory_size)
        self._node_embed_cache = {}

        self._init_model(lr)

    def _init_model(self, lr: float):
        """Initialize the model and optimizer.

        Args:
            lr: Learning rate.
        """
        w_scale = 0.01

        if self.model_type == 'Tripling':
            self.model = models.Tripling(
                embed_dim=self.embed_dim,
                sgate_l1_dim=128,
                tgate_l1_dim=128,
                T=self.T,
                hidden_dims=[50, 50, 50],
                w_scale=w_scale
            ).to(self.device)
            if self.double_dqn:
                self.target_model = models.Tripling(
                    embed_dim=self.embed_dim,
                    sgate_l1_dim=128,
                    tgate_l1_dim=128,
                    T=self.T,
                    hidden_dims=[50, 50, 50],
                    w_scale=w_scale
                ).to(self.device)
                self.target_model.load_state_dict(self.model.state_dict())
                self.target_model.eval()

        elif self.model_type == 'S2V_DQN':
            self.model = models.S2V_DQN(
                reg_hidden=self.reg_hidden,
                embed_dim=64,
                node_dim=2,
                edge_dim=4,
                T=self.T,
                w_scale=w_scale,
                avg=False
            ).to(self.device)
            if self.double_dqn:
                self.target_model = models.S2V_DQN(
                    reg_hidden=self.reg_hidden,
                    embed_dim=64,
                    node_dim=2,
                    edge_dim=4,
                    T=self.T,
                    w_scale=w_scale,
                    avg=False
                ).to(self.device)
                self.target_model.load_state_dict(self.model.state_dict())
                self.target_model.eval()
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = torch.nn.MSELoss(reduction='mean')

    def _get_node_embed(self, graph: 'IMGraph', num_epochs: int = 30) -> torch.Tensor:
        """Get node embeddings.

        Args:
            graph: Graph object.
            num_epochs: Number of PDW initial embedding training epochs.

        Returns:
            torch.Tensor: Node embedding matrix.
        """
        graph_id = id(graph)
        if graph_id not in self._node_embed_cache:
            self._node_embed_cache[graph_id] = models.get_init_node_embed(graph, num_epochs, self.device)
        return self._node_embed_cache[graph_id]

    def _setup_graph_input(self, graph: 'IMGraph', state: torch.Tensor, action: Optional[torch.Tensor] = None) -> Data:
        """Build graph input data.

        Args:
            graph: Graph object.
            state: State vector.
            action: Action index (optional).

        Returns:
            Data: PyG data object.
        """
        state_cpu = state.detach().cpu().float() if state.dim() > 0 else state.detach().cpu().float().view(1)
        edges = list(graph.edges.keys())
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weights = torch.tensor(
            [graph.edges[e] for e in edges], dtype=torch.float
        )

        if self.model_type == 'Tripling':
            node_embed = self._get_node_embed(graph).detach().cpu()
            x = torch.cat((node_embed, state_cpu.unsqueeze(dim=1)), dim=-1)
            return Data(x=x, edge_index=edge_index, edge_weight=edge_weights, y=action)

        else:
            node_dim = 2
            edge_dim = 4
            x = torch.ones(graph.num_nodes, node_dim)
            x[:, 1] = 1 - state_cpu
            edge_attr = torch.ones(len(edges), edge_dim)
            if len(edges) > 0:
                edge_attr[:, 1] = edge_weights
                edge_attr[:, 0] = state_cpu[edge_index[0]]
                edge_attr[:, 2] = torch.abs(state_cpu[edge_index[0]] - state_cpu[edge_index[1]])
            return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=action)

    def _create_batch(self, graphs: List['IMGraph'], states: List[torch.Tensor],
                      actions: Optional[List[torch.Tensor]] = None) -> Data:
        """Create batch data.

        Args:
            graphs: List of graph objects.
            states: List of state vectors.
            actions: List of action indices (optional).

        Returns:
            Data: Batch data object.
        """
        if not graphs:
            raise ValueError("graphs must not be empty")
        data_list = []
        node_offset = 0
        for i, graph in enumerate(graphs):
            action = actions[i] if actions is not None else None
            data = self._setup_graph_input(graph, states[i], action)
            if action is not None and data.y is not None:
                y = torch.as_tensor(data.y, dtype=torch.long).view(-1)
                data.y = y + node_offset
            node_offset += graph.num_nodes
            data_list.append(data)

        loader = DataLoader(data_list, batch_size=len(data_list), shuffle=False)
        for batch in loader:
            return batch.to(self.device)

    @torch.no_grad()
    def _select_action(self, graph: 'IMGraph', state: torch.Tensor, epsilon: float) -> int:
        """Select an action (internal method).

        Args:
            graph: Graph object.
            state: State vector.
            epsilon: Exploration rate.

        Returns:
            int: Index of the selected node.
        """
        available = (state == 0).nonzero().squeeze(-1).tolist()
        if not isinstance(available, list):
            available = [available]

        if random.random() < epsilon:
            return random.choice(available)

        state_tensor = state.unsqueeze(0) if state.dim() == 1 else state
        batch = self._create_batch([graph], [state_tensor])
        q_values = self.model(batch).reshape(-1)

        mask = (state_tensor.reshape(-1) == 1).to(q_values.device)
        q_values = q_values.masked_fill(mask, -1e10)
        return torch.argmax(q_values).item()

    def _memorize(self, env: IMEnvironment):
        """Store the trajectory in the replay buffer (internal method).

        Args:
            env: Environment object.
        """
        sum_rewards = [0.0]
        for reward in reversed(env.rewards):
            reward /= env.graph.num_nodes
            sum_rewards.append(reward + self.gamma * sum_rewards[-1])
        sum_rewards = sum_rewards[::-1]

        for i in range(len(env.states)):
            if i + self.n_steps < len(env.states):
                self.memory.push(
                    torch.tensor(env.states[i], dtype=torch.long),
                    torch.tensor([env.actions[i]], dtype=torch.long),
                    torch.tensor(env.states[i + self.n_steps], dtype=torch.long),
                    torch.tensor([sum_rewards[i] - (self.gamma ** self.n_steps) * sum_rewards[i + self.n_steps]],
                                 dtype=torch.float),
                    env.graph
                )
            elif i + self.n_steps == len(env.states):
                self.memory.push(
                    torch.tensor(env.states[i], dtype=torch.long),
                    torch.tensor([env.actions[i]], dtype=torch.long),
                    None,
                    torch.tensor([sum_rewards[i]], dtype=torch.float),
                    env.graph
                )

    def _fit(self):
        """Perform one training step (internal method)."""
        sample_size = min(self.batch_size, len(self.memory))
        transitions = self.memory.sample(sample_size)
        batch = Transition(*zip(*transitions))

        non_final_mask = torch.tensor(
            tuple(map(lambda s: s is not None, batch.next_state)),
            dtype=torch.bool, device=self.device
        )

        non_final_next_states = [s for s in batch.next_state if s is not None]
        non_final_graphs = [batch.graph[i] for i, s in enumerate(batch.next_state) if s is not None]

        state_batch = list(batch.state)
        action_batch = list(batch.action)
        reward_batch = torch.cat(batch.reward)
        graph_batch = list(batch.graph)

        state_action_values = self.model(
            self._create_batch(graph_batch, state_batch, action_batch)
        ).squeeze(dim=1)

        next_state_values = torch.zeros(sample_size, device=self.device)

        if len(non_final_next_states) > 0:
            batch_non_final = self._create_batch(non_final_graphs, non_final_next_states)
            target_model = self.target_model if self.double_dqn else self.model
            next_state_values[non_final_mask] = scatter_max(
                target_model(batch_non_final).squeeze(dim=1).add_(
                    torch.cat(non_final_next_states).to(self.device) * (-1e5)
                ),
                batch_non_final.batch
            )[0].clamp_(min=0).detach()

        expected_state_action_values = next_state_values * self.gamma ** self.n_steps + reward_batch.to(self.device)

        loss = self.criterion(state_action_values, expected_state_action_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def _update_target(self):
        """Update the target network (internal method)."""
        if self.double_dqn:
            self.target_model.load_state_dict(self.model.state_dict())

    def save(self, path: str):
        """Save the model.

        Args:
            path: Save path.
        """
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        """Load the model.

        Args:
            path: Model path.
        """
        self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        if self.double_dqn:
            self.target_model.load_state_dict(self.model.state_dict())

    def train(
        self,
        graphs: List['IMGraph'],
        budget: int,
        num_epochs: int,
        save_path: str,
        eval_graphs: Optional[List['IMGraph']] = None
    ):
        """Train the model.

        Args:
            graphs: List of training graphs.
            budget: Seed node budget.
            num_epochs: Number of training epochs.
            save_path: Model save path.
            eval_graphs: List of evaluation graphs (optional).
        """
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)

        if self.verbose:
            tqdm.write('Pretraining stage...')

        for _ in range(self.pretrain_episodes):
            graph = random.choice(graphs)
            env = IMEnvironment(graph, budget, method='RR', num_trials=1000)
            env.reset()
            state = torch.tensor(env.state, dtype=torch.long)

            for _ in range(budget):
                action = self._select_action(graph, state, epsilon=1.0)
                _, done = env.step(action)
                state = torch.tensor(env.state, dtype=torch.long)
                if done:
                    self._memorize(env)
                    break

        if self.verbose:
            tqdm.write('Starting training...')

        progress = tqdm(total=num_epochs, disable=not self.verbose)
        total_steps = 0

        for epoch in range(num_epochs):
            eps = self.eps_end + max(0.0, (self.eps_start - self.eps_end) * (self.eps_decay_steps - total_steps) / self.eps_decay_steps)

            for _ in range(self.episodes_per_epoch):
                graph = random.choice(graphs)
                env = IMEnvironment(graph, budget, method='RR', num_trials=1000)
                env.reset()
                state = torch.tensor(env.state, dtype=torch.long)

                for _ in range(budget):
                    action = self._select_action(graph, state, epsilon=eps)
                    _, done = env.step(action)
                    state = torch.tensor(env.state, dtype=torch.long)
                    total_steps += 1
                    if done:
                        self._memorize(env)
                        break

            self._fit()

            if (epoch + 1) % self.eval_interval == 0 and eval_graphs:
                self.model.eval()
                total_reward = 0
                for eval_graph in eval_graphs:
                    env = IMEnvironment(eval_graph, budget, method='RR', num_trials=10000)
                    env.reset()
                    state = torch.tensor(env.state, dtype=torch.long)

                    for _ in range(budget):
                        action = self._select_action(eval_graph, state, epsilon=0.0)
                        _, done = env.step(action)
                        state = torch.tensor(env.state, dtype=torch.long)
                        if done:
                            break

                    total_reward += env.prev_inf

                avg_reward = total_reward / len(eval_graphs)
                if self.verbose:
                    tqdm.write(f'Epoch {epoch + 1}/{num_epochs}: Avg Reward = {avg_reward:.2f}')
                self.model.train()

            if (epoch + 1) % self.save_interval == 0:
                self.save(f'{save_path}.epoch{epoch + 1}')

            if (epoch + 1) % self.target_update_interval == 0:
                self._update_target()

            progress.update(1)

        progress.close()
        self.save(save_path)
        if self.verbose:
            tqdm.write(f'Training complete, model saved to {save_path}')


class ToupleGDDTrainer(_BaseTrainer):
    """ToupleGDD deep reinforcement learning trainer.

    Used to train the ToupleGDD model (tripling gated graph neural network + DQN).

    Paper: ToupleGDD: A Fine-Designed Solution of Influence Maximization by Deep Reinforcement Learning
    Conference: IEEE TCSS 2024

    Attributes:
        model: Neural network model.
        device: Compute device.
        gamma: Discount factor.
        n_steps: Number of steps for n-step Q-learning.
        memory: Replay buffer.
    """

    def __init__(
        self,
        device: str = 'auto',
        gamma: float = 0.99,
        n_steps: int = 1,
        memory_size: int = 10000,
        batch_size: int = 64,
        lr: float = 1e-4,
        double_dqn: bool = True,
        embed_dim: int = 50,
        T: int = 3,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 10000,
        pretrain_episodes: int = 1000,
        episodes_per_epoch: int = 10,
        eval_interval: int = 10,
        save_interval: int = 10,
        target_update_interval: int = 100,
        verbose: bool = True
    ):
        """Initialize the ToupleGDD trainer.

        Args:
            device: Compute device, supports 'auto', 'cpu', 'cuda'.
            gamma: Discount factor, defaults to 0.99.
            n_steps: Number of steps for n-step Q-learning, defaults to 1.
            memory_size: Replay buffer size, defaults to 10000.
            batch_size: Batch size, defaults to 64.
            lr: Learning rate, defaults to 1e-4.
            double_dqn: Whether to use Double DQN, defaults to True.
            embed_dim: Embedding dimension, defaults to 50.
            T: Number of GNN layers, defaults to 3.
            eps_start: Initial exploration rate, defaults to 1.0.
            eps_end: Final exploration rate, defaults to 0.05.
            eps_decay_steps: Number of exploration rate decay steps, defaults to 10000.
            pretrain_episodes: Number of pretraining episodes, defaults to 1000.
            episodes_per_epoch: Number of training episodes per epoch, defaults to 10.
            eval_interval: Evaluation interval, defaults to 10.
            save_interval: Save interval, defaults to 10.
            target_update_interval: Target network update interval, defaults to 100.
            verbose: Whether to show progress, defaults to True.
        """
        super().__init__(
            model_type='Tripling',
            device=device,
            gamma=gamma,
            n_steps=n_steps,
            memory_size=memory_size,
            batch_size=batch_size,
            lr=lr,
            double_dqn=double_dqn,
            embed_dim=embed_dim,
            T=T,
            eps_start=eps_start,
            eps_end=eps_end,
            eps_decay_steps=eps_decay_steps,
            pretrain_episodes=pretrain_episodes,
            episodes_per_epoch=episodes_per_epoch,
            eval_interval=eval_interval,
            save_interval=save_interval,
            target_update_interval=target_update_interval,
            verbose=verbose
        )


class S2VDQNTrainer(_BaseTrainer):
    """S2V-DQN deep reinforcement learning trainer.

    Used to train the S2V-DQN model (Structure2Vec + DQN).

    Paper: Learning Combinatorial Optimization Algorithms over Graphs
    Conference: NeurIPS 2017

    Attributes:
        model: Neural network model.
        device: Compute device.
        gamma: Discount factor.
        n_steps: Number of steps for n-step Q-learning.
        memory: Replay buffer.
    """

    def __init__(
        self,
        device: str = 'auto',
        gamma: float = 0.99,
        n_steps: int = 1,
        memory_size: int = 10000,
        batch_size: int = 64,
        lr: float = 1e-4,
        double_dqn: bool = True,
        reg_hidden: int = 32,
        T: int = 3,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 10000,
        pretrain_episodes: int = 1000,
        episodes_per_epoch: int = 10,
        eval_interval: int = 10,
        save_interval: int = 10,
        target_update_interval: int = 100,
        verbose: bool = True
    ):
        """Initialize the S2V-DQN trainer.

        Args:
            device: Compute device, supports 'auto', 'cpu', 'cuda'.
            gamma: Discount factor, defaults to 0.99.
            n_steps: Number of steps for n-step Q-learning, defaults to 1.
            memory_size: Replay buffer size, defaults to 10000.
            batch_size: Batch size, defaults to 64.
            lr: Learning rate, defaults to 1e-4.
            double_dqn: Whether to use Double DQN, defaults to True.
            reg_hidden: Regression hidden layer dimension, defaults to 32.
            T: Number of GNN layers, defaults to 3.
            eps_start: Initial exploration rate, defaults to 1.0.
            eps_end: Final exploration rate, defaults to 0.05.
            eps_decay_steps: Number of exploration rate decay steps, defaults to 10000.
            pretrain_episodes: Number of pretraining episodes, defaults to 1000.
            episodes_per_epoch: Number of training episodes per epoch, defaults to 10.
            eval_interval: Evaluation interval, defaults to 10.
            save_interval: Save interval, defaults to 10.
            target_update_interval: Target network update interval, defaults to 100.
            verbose: Whether to show progress, defaults to True.
        """
        super().__init__(
            model_type='S2V_DQN',
            device=device,
            gamma=gamma,
            n_steps=n_steps,
            memory_size=memory_size,
            batch_size=batch_size,
            lr=lr,
            double_dqn=double_dqn,
            reg_hidden=reg_hidden,
            T=T,
            eps_start=eps_start,
            eps_end=eps_end,
            eps_decay_steps=eps_decay_steps,
            pretrain_episodes=pretrain_episodes,
            episodes_per_epoch=episodes_per_epoch,
            eval_interval=eval_interval,
            save_interval=save_interval,
            target_update_interval=target_update_interval,
            verbose=verbose
        )
