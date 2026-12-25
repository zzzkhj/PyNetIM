"""BiGDN model trainer."""

import os
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

import torch
from tqdm import tqdm

from .agent import Agent, StudentAgent, ReplayBuffer, get_q_net_input
from .environment import GraphEnvironment
from .models import QValueNet, NodeEncoder

if TYPE_CHECKING:
    from .....graph import IMGraph


class BiGDNTrainer:
    """BiGDN trainer.

    Used to train BiGDN and BiGDNS models.

    References:
        Zhu, W., Zhang, K., Zhong, J., Hou, C., & Ji, J. (2025). BiGDN: An end-to-end
        influence maximization framework based on deep reinforcement learning and graph
        neural networks. Expert Systems with Applications, 270, 126384.
    """

    def __init__(
        self,
        num_features: int = 64,
        gamma: float = 0.99,
        lr: float = 0.001,
        target_update: int = 100,
        n_steps: int = 2,
        ntype: str = 'DQN',
        memory_size: int = 50000,
        batch_size: int = 16,
        device: str = 'auto',
        is_student: bool = False,
        teacher_path: Optional[str] = None,
        encoder_path: Optional[str] = None,
        alpha: float = 0.5,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 10000,
        pretrain_episodes: int = 100,
        episodes_per_epoch: int = 10,
        eval_interval: int = 10,
        save_interval: int = 100,
        target_update_interval: int = 100,
        method: str = 'MC',
        num_trials: int = 1000,
        verbose: bool = True
    ):
        """Initialize the trainer.

        Args:
            num_features: Feature dimension, defaults to 64.
            gamma: Discount factor, defaults to 0.99.
            lr: Learning rate, defaults to 0.001.
            target_update: Target network update interval, defaults to 100.
            n_steps: Number of steps for n-step Q-learning, defaults to 2.
            ntype: Network type, defaults to 'DQN'.
            memory_size: Replay buffer size, defaults to 50000.
            batch_size: Batch size, defaults to 16.
            device: Compute device, supports 'auto', 'cpu', 'cuda'.
            is_student: Whether this is a student model, defaults to False.
            teacher_path: Path to the teacher model (used only for student models).
            encoder_path: Path to NodeEncoder pretrained weights (used only for BiGDN, not needed for BiGDNS).
            alpha: Knowledge distillation weight (used only for student models).
            eps_start: Initial exploration rate, defaults to 1.0.
            eps_end: Final exploration rate, defaults to 0.05.
            eps_decay_steps: Number of exploration rate decay steps, defaults to 10000.
            pretrain_episodes: Number of pretraining episodes, defaults to 100.
            episodes_per_epoch: Number of training episodes per epoch, defaults to 10.
            eval_interval: Evaluation interval, defaults to 10.
            save_interval: Save interval, defaults to 100.
            target_update_interval: Target network update interval, defaults to 100.
            method: Influence estimation method, defaults to 'MC'.
            num_trials: Number of trials for influence estimation, defaults to 1000.
            verbose: Whether to show progress, defaults to True.
        """
        self.num_features = num_features
        self.gamma = gamma
        self.lr = lr
        self.target_update = target_update
        self.n_steps = n_steps
        self.ntype = ntype
        self.batch_size = batch_size
        self.is_student = is_student
        self.alpha = alpha
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.pretrain_episodes = pretrain_episodes
        self.episodes_per_epoch = episodes_per_epoch
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.target_update_interval = target_update_interval
        self.method = method
        self.num_trials = num_trials
        self.verbose = verbose

        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.memory = ReplayBuffer(memory_size)

        if is_student:
            teacher_q_net = QValueNet(num_features).to(self.device)
            if teacher_path is not None and Path(teacher_path).exists():
                teacher_q_net.load_state_dict(
                    torch.load(teacher_path, map_location=self.device, weights_only=True)
                )
            self.agent = StudentAgent(
                num_features=num_features,
                gamma=gamma,
                epsilon=1.0,
                lr=lr,
                device=self.device,
                teacher=teacher_q_net,
                alpha=alpha,
                target_update=target_update,
                n_steps=n_steps,
                ntype=ntype
            )
        else:
            self.agent = Agent(
                num_features=num_features,
                gamma=gamma,
                epsilon=1.0,
                lr=lr,
                device=self.device,
                target_update=target_update,
                n_steps=n_steps,
                ntype=ntype,
                encoder_param_path=encoder_path
            )

    def _select_action(self, graph: 'IMGraph', state: List[int], epsilon: float) -> int:
        """Select an action (internal method).

        Args:
            graph: Graph object.
            state: State vector.
            epsilon: Exploration rate.

        Returns:
            int: Index of the selected node.
        """
        import random
        available = [i for i in range(len(state)) if state[i] == 0]
        if not available:
            return -1

        if random.random() < epsilon:
            return random.choice(available)

        self.agent.q_net.eval()
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float, device=self.device)
            data = get_q_net_input([graph], self.num_features, self.device)
            q_values = self.agent.q_net(data.x, data.edge_index, data.edge_weight, data.batch, state_tensor)

            for i in range(len(state)):
                if state[i] == 1:
                    q_values[i] = -1e10

            best_node = q_values.argmax().item()
        self.agent.q_net.train()
        return best_node

    def _memorize(self, env: GraphEnvironment):
        """Store the trajectory in the replay buffer (internal method).

        Args:
            env: Environment object.
        """
        for i in range(len(env.actions)):
            state = env.states[i]
            action = env.actions[i]
            reward = env.rewards[i]

            if i + 1 < len(env.states):
                next_state = env.states[i + 1]
                done = (i == len(env.actions) - 1)
            else:
                next_state = [0] * len(state)
                done = True

            self.memory.add(state, action, reward, next_state, done, env.graph)

    def _fit(self):
        """Perform one training step (internal method)."""
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones, graphs = self.memory.sample(self.batch_size)
        self.agent.update(states, actions, rewards, next_states, graphs, dones)

    def _update_target(self):
        """Update the target network (internal method)."""
        self.agent.target_q_net.load_state_dict(self.agent.q_net.state_dict())

    def save(self, path: str):
        """Save the model.

        Args:
            path: Save path.
        """
        torch.save(self.agent.q_net.state_dict(), path)

    def load(self, path: str):
        """Load the model.

        Args:
            path: Model path.
        """
        self.agent.q_net.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        self.agent.target_q_net.load_state_dict(self.agent.q_net.state_dict())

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
        import random

        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)

        if self.verbose:
            tqdm.write('Pretraining stage...')

        for _ in range(self.pretrain_episodes):
            graph = random.choice(graphs)
            env = GraphEnvironment([graph], k=budget, gamma=self.gamma, n_steps=self.n_steps, method=self.method, num_trials=self.num_trials)
            state = env.reset()

            for _ in range(budget):
                action = self._select_action(graph, state, epsilon=1.0)
                if action == -1:
                    break
                _, state, done = env.step(action)
                if done:
                    self._memorize(env)
                    break

        if self.verbose:
            tqdm.write('Starting training...')

        progress = tqdm(total=num_epochs, disable=not self.verbose, desc=f'Training {"BiGDNS" if self.is_student else "BiGDN"} on {len(graphs)} graphs')
        total_steps = 0

        for epoch in range(num_epochs):
            eps = self.eps_end + max(0.0, (self.eps_start - self.eps_end) * (self.eps_decay_steps - total_steps) / self.eps_decay_steps)

            for _ in range(self.episodes_per_epoch):
                graph = random.choice(graphs)
                env = GraphEnvironment([graph], k=budget, gamma=self.gamma, n_steps=self.n_steps, method=self.method, num_trials=self.num_trials)
                state = env.reset()

                for _ in range(budget):
                    action = self._select_action(graph, state, epsilon=eps)
                    if action == -1:
                        break
                    _, state, done = env.step(action)
                    total_steps += 1
                    if done:
                        self._memorize(env)
                        break

            self._fit()

            if (epoch + 1) % self.target_update_interval == 0:
                self._update_target()

            if (epoch + 1) % self.eval_interval == 0 and eval_graphs:
                self.agent.q_net.eval()
                total_reward = 0
                for eval_graph in eval_graphs:
                    env = GraphEnvironment([eval_graph], k=budget, gamma=self.gamma, n_steps=self.n_steps, method=self.method, num_trials=self.num_trials * 10)
                    state = env.reset()

                    for _ in range(budget):
                        action = self._select_action(eval_graph, state, epsilon=0.0)
                        if action == -1:
                            break
                        _, state, done = env.step(action)
                        if done:
                            break

                    total_reward += env.preview_reward

                avg_reward = total_reward / len(eval_graphs)
                if self.verbose:
                    tqdm.write(f'Epoch {epoch + 1}/{num_epochs}: Avg Reward = {avg_reward:.2f}, Buffer = {len(self.memory)}')
                self.agent.q_net.train()

            if (epoch + 1) % self.save_interval == 0:
                self.save(f'{save_path}.epoch{epoch + 1}')

            progress.update(1)

        progress.close()
        self.save(save_path)
        if self.verbose:
            tqdm.write(f'Training complete, model saved to {save_path}')


class BiGDNNodeEncoderTrainer:
    """BiGDN NodeEncoder pretrainer.

    Pretrains NodeEncoder via supervised learning to predict the normalized
    influence value of each node when used alone as a seed node. The pretrained
    NodeEncoder can be used to initialize the BiGDN model.

    Attributes:
        encoder: NodeEncoder model.
        device: Compute device.
        num_features: Feature dimension.
    """

    def __init__(
        self,
        num_features: int = 64,
        lr: float = 0.001,
        device: str = 'auto'
    ):
        """Initialize the BiGDN NodeEncoder pretrainer.

        Args:
            num_features: Feature dimension, defaults to 64.
            lr: Learning rate, defaults to 0.001.
            device: Compute device, supports 'auto', 'cpu', 'cuda'.
        """
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.num_features = num_features
        self.encoder = NodeEncoder(num_features).to(self.device)
        self.optimizer = torch.optim.Adam(self.encoder.parameters(), lr=lr)
        self._data_list = []

    def prepare_data(
        self,
        graphs: List['IMGraph'],
        num_trials: int = 10000,
        verbose: bool = True
    ) -> None:
        """Prepare training data.

        Computes the influence value of each node for each graph as labels.

        Args:
            graphs: List of training graphs.
            num_trials: Number of MC simulation trials used to compute influence values, defaults to 10000.
            verbose: Whether to show progress, defaults to True.
        """
        import numpy as np
        from torch_geometric.data import Data

        self._data_list = []

        if verbose:
            tqdm.write('Preparing training data...')

        for graph in graphs:
            y_g = np.zeros(graph.num_nodes, dtype=float)
            for node in range(graph.num_nodes):
                y_g[node] = _compute_influence_mc(graph, [node], num_trials) / graph.num_nodes

            y = y_g
            y = (y - y.min()) / (y.max() - y.min() + 1e-8)

            edge_index = [[], []]
            edge_weight = []
            for u in range(graph.num_nodes):
                for v, w in graph.out_neighbors_with_weights(u):
                    edge_index[0].append(u)
                    edge_index[1].append(v)
                    edge_weight.append(w)

            x = torch.ones(graph.num_nodes, self.num_features * 2, dtype=torch.float)
            edge_index = torch.tensor(edge_index, dtype=torch.long)
            edge_weight = torch.tensor(edge_weight, dtype=torch.float)
            y = torch.tensor(y, dtype=torch.float)
            data = Data(x, edge_index, y=y, edge_weight=edge_weight)
            self._data_list.append(data.to(self.device))

    def train(
        self,
        graphs: List['IMGraph'],
        num_epochs: int = 100,
        save_path: Optional[str] = None,
        num_trials: int = 10000,
        verbose: bool = True
    ) -> NodeEncoder:
        """Train the NodeEncoder.

        Args:
            graphs: List of training graphs.
            num_epochs: Number of training epochs, defaults to 100.
            save_path: Model save path.
            num_trials: Number of MC simulation trials used to compute influence values, defaults to 10000.
            verbose: Whether to show progress, defaults to True.

        Returns:
            NodeEncoder: Trained NodeEncoder.
        """
        if not self._data_list:
            self.prepare_data(graphs, num_trials, verbose)

        progress = tqdm(total=num_epochs, disable=not verbose, desc='Pretraining NodeEncoder')

        for epoch in range(num_epochs):
            total_loss = 0
            for data in self._data_list:
                self.optimizer.zero_grad()
                out, _ = self.encoder(data.x, data.edge_index, data.edge_weight)
                loss = torch.nn.functional.mse_loss(out, data.y)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

            if verbose and (epoch + 1) % 10 == 0:
                avg_loss = total_loss / len(self._data_list)
                tqdm.write(f'Epoch {epoch + 1}/{num_epochs}: Avg Loss = {avg_loss:.4f}')

            progress.update(1)

        progress.close()

        if save_path is not None:
            self.save(save_path)
            if verbose:
                tqdm.write(f'NodeEncoder saved to {save_path}')

        return self.encoder

    def save(self, path: str) -> None:
        """Save the model.

        Args:
            path: Save path.
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save(self.encoder.state_dict(), path)

    def load(self, path: str) -> None:
        """Load the model.

        Args:
            path: Model path.
        """
        self.encoder.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))


def _compute_influence_mc(graph: 'IMGraph', seeds: List[int], num_trials: int = 1000) -> float:
    """Compute influence using MC simulation.

    Args:
        graph: Graph object.
        seeds: List of seed nodes.
        num_trials: Number of simulation trials.

    Returns:
        float: Average influence value.
    """
    if not seeds:
        return 0.0

    from .....diffusion_model import IndependentCascadeModel

    ic_model = IndependentCascadeModel(graph, set(seeds))
    avg_activated = ic_model.run_monte_carlo_diffusion(num_trials)
    return avg_activated
