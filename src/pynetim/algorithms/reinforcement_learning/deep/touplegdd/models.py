"""ToupleGDD core neural networks and PDW initial embedding model."""

import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean, scatter_add, scatter_softmax, scatter_max
from torch.nn import Embedding
from torch.utils.data import DataLoader
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pynetim import IMGraph

EPS = 1e-15


class S2V_DQN(nn.Module):
    """Structure2Vec DQN neural network model.

    References:
        Dai H, Khalil E B, Zhang Y, Dilkina B, Song L. Learning Combinatorial Optimization
        Algorithms over Graphs. Advances in Neural Information Processing Systems (NeurIPS), 2017.
    """

    def __init__(self, reg_hidden, embed_dim, node_dim, edge_dim, T, w_scale, avg=False):
        super(S2V_DQN, self).__init__()
        self.T = T
        self.embed_dim = embed_dim
        self.reg_hidden = reg_hidden
        self.avg = avg

        self.w_n2l = torch.nn.Parameter(torch.Tensor(node_dim, embed_dim))
        torch.nn.init.normal_(self.w_n2l, mean=0, std=w_scale)

        self.w_e2l = torch.nn.Parameter(torch.Tensor(edge_dim, embed_dim))
        torch.nn.init.normal_(self.w_e2l, mean=0, std=w_scale)

        self.p_node_conv = torch.nn.Parameter(torch.Tensor(embed_dim, embed_dim))
        torch.nn.init.normal_(self.p_node_conv, mean=0, std=w_scale)

        self.trans_node_1 = torch.nn.Parameter(torch.Tensor(embed_dim, embed_dim))
        torch.nn.init.normal_(self.trans_node_1, mean=0, std=w_scale)

        self.trans_node_2 = torch.nn.Parameter(torch.Tensor(embed_dim, embed_dim))
        torch.nn.init.normal_(self.trans_node_2, mean=0, std=w_scale)

        if self.reg_hidden > 0:
            self.h1_weight = torch.nn.Parameter(torch.Tensor(2 * embed_dim, reg_hidden))
            torch.nn.init.normal_(self.h1_weight, mean=0, std=w_scale)
            self.h2_weight = torch.nn.Parameter(torch.Tensor(reg_hidden, 1))
            torch.nn.init.normal_(self.h2_weight, mean=0, std=w_scale)
            self.last_w = self.h2_weight
        else:
            self.h1_weight = torch.nn.Parameter(torch.Tensor(2 * embed_dim, 1))
            torch.nn.init.normal_(self.h1_weight, mean=0, std=w_scale)
            self.last_w = self.h1_weight

        self.scatter_aggr = (scatter_mean if self.avg else scatter_add)

    def forward(self, data):
        # Use local variables to avoid in-place modifications of the input Data.x / Data.edge_attr
        """Forward pass, computing Q values for nodes or state-action pairs.

        Args:
            data: PyG graph data object.

        Returns:
            torch.Tensor: Predicted Q values.
        """
        x = F.relu(torch.matmul(data.x, self.w_n2l))
        edge_attr = torch.matmul(data.edge_attr, self.w_e2l)

        for _ in range(self.T):
            msg_linear = torch.matmul(x, self.p_node_conv)
            n2e_linear = msg_linear[data.edge_index[0]]
            edge_rep = torch.add(n2e_linear, edge_attr)
            edge_rep = F.relu(edge_rep)
            e2n = self.scatter_aggr(edge_rep, data.edge_index[1], dim=0, dim_size=x.size(0))
            x = torch.add(torch.matmul(e2n, self.trans_node_1),
                          torch.matmul(x, self.trans_node_2))
            x = F.relu(x)

        y_potential = self.scatter_aggr(x, data.batch, dim=0)
        if data.y is not None:
            action_embed = x[data.y]
            embed_s_a = torch.cat((action_embed, y_potential), dim=-1)
            last_output = embed_s_a
            if self.reg_hidden > 0:
                hidden = torch.matmul(embed_s_a, self.h1_weight)
                last_output = F.relu(hidden)
            q_pred = torch.matmul(last_output, self.last_w)
            return q_pred
        else:
            rep_y = y_potential[data.batch]
            embed_s_a_all = torch.cat((x, rep_y), dim=-1)
            last_output = embed_s_a_all
            if self.reg_hidden > 0:
                hidden = torch.matmul(embed_s_a_all, self.h1_weight)
                last_output = torch.relu(hidden)
            q_on_all = torch.matmul(last_output, self.last_w)
            return q_on_all


class Tripling(nn.Module):
    """Tripling tripling gated graph neural network model.

    References:
        Chen T, Yan S, Guo J, Wu W. ToupleGDD: A Fine-Designed Solution of Influence
        Maximization by Deep Reinforcement Learning. IEEE Transactions on Computational
        Social Systems, 2024.
    """

    def __init__(self, embed_dim, sgate_l1_dim, tgate_l1_dim, T, hidden_dims, w_scale):
        super(Tripling, self).__init__()
        self.embed_dim = embed_dim
        self.sgate_l1_dim = sgate_l1_dim
        self.tgate_l1_dim = tgate_l1_dim
        self.T = T
        self.hidden_dims = hidden_dims.copy()
        self.hidden_dims.insert(0, embed_dim)
        self.trans_weights = nn.ParameterList()

        self.influgate_etas = nn.ParameterList()
        self.state_weights_self = nn.ParameterList()
        self.state_weights_neibor = nn.ParameterList()
        self.state_weights_attention = nn.ParameterList()
        self.state_weights_edge = nn.ParameterList()

        self.source_betas = nn.ParameterList()
        self.sourcegate_layer1s = nn.ModuleList()
        self.sourcegate_layer2s = nn.ModuleList()
        self.source_weights_self = nn.ParameterList()
        self.source_weights_neibor = nn.ParameterList()
        self.source_weights_state = nn.ParameterList()
        self.source_weights_attention = nn.ParameterList()
        self.source_weights_edge = nn.ParameterList()

        self.target_taus = nn.ParameterList()
        self.targetgate_layer1s = nn.ModuleList()
        self.targetgate_layer2s = nn.ModuleList()
        self.target_weights_self = nn.ParameterList()
        self.target_weights_neibor = nn.ParameterList()
        self.target_weights_state = nn.ParameterList()
        self.target_weights_attention = nn.ParameterList()
        self.target_weights_edge = nn.ParameterList()

        for i in range(1, T + 1):
            self.trans_weights.append(torch.nn.Parameter(torch.Tensor(self.hidden_dims[i - 1], self.hidden_dims[i])))
            torch.nn.init.normal_(self.trans_weights[-1], mean=0, std=w_scale)

            self.influgate_etas.append(torch.nn.Parameter(torch.Tensor(2 * self.hidden_dims[i], 1)))
            torch.nn.init.normal_(self.influgate_etas[-1], mean=0, std=w_scale)
            self.state_weights_self.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.state_weights_self[-1], mean=0, std=w_scale)
            self.state_weights_neibor.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.state_weights_neibor[-1], mean=0, std=w_scale)
            self.state_weights_attention.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.state_weights_attention[-1], mean=0, std=w_scale)
            self.state_weights_edge.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.state_weights_edge[-1], mean=0, std=w_scale)

            self.source_betas.append(torch.nn.Parameter(torch.Tensor(2 * self.hidden_dims[i], 1)))
            torch.nn.init.normal_(self.source_betas[-1], mean=0, std=w_scale)
            self.sourcegate_layer1s.append(torch.nn.Linear(self.hidden_dims[i - 1], sgate_l1_dim, True))
            self.sourcegate_layer2s.append(torch.nn.Linear(sgate_l1_dim, self.hidden_dims[i], True))
            self.source_weights_self.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.source_weights_self[-1], mean=0, std=w_scale)
            self.source_weights_neibor.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.source_weights_neibor[-1], mean=0, std=w_scale)
            self.source_weights_state.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.source_weights_state[-1], mean=0, std=w_scale)
            self.source_weights_attention.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.source_weights_attention[-1], mean=0, std=w_scale)
            self.source_weights_edge.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.source_weights_edge[-1], mean=0, std=w_scale)

            self.target_taus.append(torch.nn.Parameter(torch.Tensor(2 * self.hidden_dims[i], 1)))
            torch.nn.init.normal_(self.target_taus[-1], mean=0, std=w_scale)
            self.targetgate_layer1s.append(torch.nn.Linear(self.hidden_dims[i - 1], tgate_l1_dim, True))
            self.targetgate_layer2s.append(torch.nn.Linear(tgate_l1_dim, self.hidden_dims[i], True))
            self.target_weights_self.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.target_weights_self[-1], mean=0, std=w_scale)
            self.target_weights_neibor.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.target_weights_neibor[-1], mean=0, std=w_scale)
            self.target_weights_state.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.target_weights_state[-1], mean=0, std=w_scale)
            self.target_weights_attention.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.target_weights_attention[-1], mean=0, std=w_scale)
            self.target_weights_edge.append(torch.nn.Parameter(torch.Tensor(1)))
            torch.nn.init.normal_(self.target_weights_edge[-1], mean=0, std=w_scale)

        self.theta1 = torch.nn.Parameter(torch.Tensor(3 * self.hidden_dims[-1], 1))
        torch.nn.init.normal_(self.theta1, mean=0, std=w_scale)
        self.theta2 = torch.nn.Parameter(torch.Tensor(self.hidden_dims[-1], self.hidden_dims[-1]))
        torch.nn.init.normal_(self.theta2, mean=0, std=w_scale)
        self.theta3 = torch.nn.Parameter(torch.Tensor(self.hidden_dims[-1], self.hidden_dims[-1]))
        torch.nn.init.normal_(self.theta3, mean=0, std=w_scale)
        self.theta4 = torch.nn.Parameter(torch.Tensor(self.hidden_dims[-1], self.hidden_dims[-1]))
        torch.nn.init.normal_(self.theta4, mean=0, std=w_scale)

    def forward(self, data):
        """Forward pass, computing Q values based on the tripling gated graph neural network.

        Args:
            data: PyG graph data object.

        Returns:
            torch.Tensor: Predicted Q values.
        """
        source_influ = data.x[:, :self.hidden_dims[0]]
        target_influ = data.x[:, self.hidden_dims[0]:2 * self.hidden_dims[0]]
        state = data.x[:, -1]
        for i in range(0, self.T):
            trans_source_influ = torch.matmul(source_influ, self.trans_weights[i])
            trans_target_influ = torch.matmul(target_influ, self.trans_weights[i])
            trans_influ = torch.cat((trans_source_influ[data.edge_index[0]], trans_target_influ[data.edge_index[1]]),
                                    dim=-1)

            e_uv = torch.matmul(trans_influ, self.influgate_etas[i]).squeeze(dim=1)
            e_uv = F.leaky_relu(e_uv, 0.2)
            influgate = scatter_softmax(e_uv, data.edge_index[1])
            influgate = influgate * self.state_weights_attention[i] + data.edge_weight * self.state_weights_edge[i]

            a_v = scatter_add(influgate * state[data.edge_index[0]], data.edge_index[1], dim_size=data.x.size(0))
            new_state = torch.sigmoid(state * self.state_weights_self[i] + a_v * self.state_weights_neibor[i])
            new_state = new_state * (1 - data.x[:, -1]) + data.x[:, -1]

            f_vw = torch.matmul(trans_influ, self.source_betas[i]).squeeze(dim=1)
            f_vw = F.leaky_relu(f_vw, 0.2)
            alpha_vw = scatter_softmax(f_vw, data.edge_index[0])
            alpha_vw = alpha_vw * self.source_weights_attention[i] + data.edge_weight * self.source_weights_edge[i]

            sourcegate = F.leaky_relu(
                self.sourcegate_layer2s[i](F.leaky_relu(self.sourcegate_layer1s[i](target_influ[data.edge_index[1]]), 0.2)),
                0.2)
            b_v = scatter_add(alpha_vw.unsqueeze(dim=1) * sourcegate, data.edge_index[0], dim=0, dim_size=data.x.size(0))
            new_source_influ = F.leaky_relu(trans_source_influ * self.source_weights_self[i] +
                                            b_v * self.source_weights_neibor[i] +
                                            (state * self.source_weights_state[i]).unsqueeze(dim=1))

            d_uv = torch.matmul(trans_influ, self.target_taus[i]).squeeze(dim=1)
            d_uv = F.leaky_relu(d_uv, 0.2)
            phi_uv = scatter_softmax(d_uv, data.edge_index[1])
            phi_uv = phi_uv * self.target_weights_attention[i] + data.edge_weight * self.target_weights_edge[i]

            targetgate = F.leaky_relu(
                self.targetgate_layer2s[i](F.leaky_relu(self.targetgate_layer1s[i](source_influ[data.edge_index[0]]), 0.2)),
                0.2)
            c_v = scatter_add(phi_uv.unsqueeze(dim=1) * targetgate, data.edge_index[1], dim=0, dim_size=data.x.size(0))
            new_target_influ = F.leaky_relu(trans_target_influ * self.target_weights_self[i] +
                                            c_v * self.target_weights_neibor[i] +
                                            (state * self.target_weights_state[i]).unsqueeze(dim=1))

            state = new_state
            source_influ = new_source_influ
            target_influ = new_target_influ

        if data.y is not None:
            S_v = source_influ[data.y]
            not_y = torch.ones(target_influ.size(0), dtype=torch.bool, device=data.y.device)
            not_y[data.y] = False
            not_selected = data.x[:, -1] == 0
            not_idx = torch.logical_and(not_y, not_selected)

            batch_idx = data.batch[not_idx]
            T_u = target_influ[not_idx]

            is_idx = data.x[:, -1] == 1
            batch_is_idx = data.batch[is_idx]
            S_w = source_influ[is_idx]

            q_pred = torch.matmul(F.leaky_relu(torch.cat([
                torch.matmul(S_v, self.theta2),
                torch.matmul(scatter_add(S_w, batch_is_idx, dim=0, dim_size=data.batch[-1].item() + 1), self.theta4),
                torch.matmul(scatter_add(T_u, batch_idx, dim=0, dim_size=data.batch[-1].item() + 1), self.theta3)
            ], dim=-1)), self.theta1)

            return q_pred
        else:
            target_influ[data.x[:, -1] == 1] = 0.0
            state[data.x[:, -1] == 1] = 1.0

            source_influ_copy = source_influ.clone()
            source_influ[data.x[:, -1] == 0] = 0.0
            source_influ_w = scatter_add(source_influ, data.batch, dim=0).repeat_interleave(
                scatter_add(torch.ones(data.batch.size(0), dtype=torch.long, device=data.batch.device), data.batch), dim=0)
            source_influ_w[data.x[:, -1] == 1] = 0.0
            source_influ_copy[data.x[:, -1] == 1] = 0.0

            q_on_all = torch.matmul(F.leaky_relu(torch.cat([
                torch.matmul(source_influ_copy, self.theta2),
                torch.matmul(source_influ_w, self.theta4),
                torch.matmul(scatter_add(target_influ, data.batch, dim=0).repeat_interleave(
                    scatter_add(torch.ones(data.batch.size(0), dtype=torch.long, device=data.batch.device), data.batch),
                    dim=0) - target_influ, self.theta3)
            ], dim=-1)), self.theta1)

            return q_on_all


class PDWEmbedding(nn.Module):
    """The PDW (personalized DeepWalk) initial node embedding model from the ToupleGDD paper.

    PDW is not standard DeepWalk; inspired by Inf2vec, it constructs local and
    global influence contexts for each node:

    - Local influence context: perform a random walk with restart (RWR, paper restart
      probability 0.15) starting from node u until ``alpha * context_length`` nodes
      are collected;
    - Global influence context: uniformly sample ``(1 - alpha) * context_length``
      nodes from the r-hop out-neighbor set of u;
    - Trained with Source/Target dual embeddings and skip-gram negative sampling,
      outputting a ``2 * embedding_dim``-dimensional vector per node formed by
      concatenating ``[S_u, T_u]``.

    References:
        Chen T, Yan S, Guo J, Wu W. ToupleGDD: A Fine-Designed Solution of Influence
        Maximization by Deep Reinforcement Learning. IEEE Transactions on Computational
        Social Systems, 2024. (Section IV-A, Algorithm 1)
        Feng S, Cong G, Khan A, Li X, Liu Y, Chee Y M. Inf2vec: Latent Representation
        Model for Social Influence Embedding. IEEE ICDE, 2018.
    """

    def __init__(self, graph: "IMGraph", embedding_dim=50, context_length=10, alpha=0.5,
                 restart_prob=0.15, r_hop=5, walks_per_node=1,
                 num_negative_samples=1, sparse=False):
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be greater than 0")
        if context_length <= 0:
            raise ValueError("context_length must be greater than 0")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be within [0, 1]")
        if not 0.0 <= restart_prob <= 1.0:
            raise ValueError("restart_prob must be within [0, 1]")
        if r_hop < 1:
            raise ValueError("r_hop must be greater than or equal to 1")
        if walks_per_node < 1:
            raise ValueError("walks_per_node must be greater than or equal to 1")
        if num_negative_samples < 0:
            raise ValueError("num_negative_samples cannot be negative")

        self.graph = graph
        self.embedding_dim = embedding_dim
        self.context_length = context_length
        self.alpha = alpha
        self.restart_prob = restart_prob
        self.r_hop = r_hop
        self.walks_per_node = walks_per_node
        self.num_negative_samples = num_negative_samples

        local_size = int(round(alpha * context_length))
        if alpha > 0.0 and local_size == 0:
            local_size = 1
        self.local_size = min(local_size, context_length)
        self.global_size = context_length - self.local_size

        self.source_embedding = Embedding(graph.num_nodes, embedding_dim, sparse=sparse)
        self.target_embedding = Embedding(graph.num_nodes, embedding_dim, sparse=sparse)
        self._children_cache = {}

        self.reset_parameters()

    def reset_parameters(self):
        """Reinitialize the Source/Target embeddings with Gaussian N(0, 0.01) as in Algorithm 1 of the paper."""
        nn.init.normal_(self.source_embedding.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.target_embedding.weight, mean=0.0, std=0.01)

    def forward(self, batch=None):
        """Return the concatenated Source/Target embeddings of nodes.

        Args:
            batch: Node index tensor, defaults to None (return all nodes).

        Returns:
            torch.Tensor: Node embedding matrix.
        """
        emb = torch.cat((self.source_embedding.weight, self.target_embedding.weight), dim=-1)
        return emb if batch is None else emb.index_select(0, batch)

    def loader(self, **kwargs):
        """Build a data loader for per-node sampling.

        Args:
            **kwargs: Parameters passed to DataLoader.

        Returns:
            DataLoader: Data loader.
        """
        return DataLoader(range(self.graph.num_nodes),
                          collate_fn=self.sample, **kwargs)

    def _get_children(self, node):
        if node not in self._children_cache:
            self._children_cache[node] = list(self.graph.out_neighbors(node))
        return self._children_cache[node]

    def local_context(self, start, size, rand):
        """Sample the local influence context via a random walk with restart (RWR)."""
        if size <= 0:
            return []
        context = []
        seen = {start}
        current = start
        # The unique neighbors may be insufficient or the graph may contain self-loops; set a step limit to avoid infinite loops
        max_steps = max(size * 10, 10)
        for _ in range(max_steps):
            if len(context) >= size:
                break
            children = self._get_children(current)
            if not children or (current != start and rand.random() < self.restart_prob):
                current = start
                children = self._get_children(current)
                if not children:
                    break
            current = rand.choice(children)
            if current != start and current not in seen:
                seen.add(current)
                context.append(current)
        return context

    def r_hop_out_neighbors(self, start):
        """Get the 1..r hop out-neighbor set of start (excluding start)."""
        visited = {start}
        frontier = {start}
        for _ in range(self.r_hop):
            next_frontier = set()
            for node in frontier:
                next_frontier.update(self._get_children(node))
            frontier = next_frontier - visited
            if not frontier:
                break
            visited.update(frontier)
        visited.discard(start)
        return list(visited)

    def global_context(self, r_hop_neighbors, size, rand):
        """Uniformly sample the global influence context from the r-hop out-neighbor set."""
        if size <= 0 or not r_hop_neighbors:
            return []
        if len(r_hop_neighbors) <= size:
            return list(r_hop_neighbors)
        return rand.sample(r_hop_neighbors, size)

    def _sample_negative(self, source, positive, rand):
        num_nodes = self.graph.num_nodes
        if num_nodes <= 2:
            return None
        while True:
            node = rand.randrange(num_nodes)
            if node != source and node != positive:
                return node

    def sample(self, batch):
        """Sample local/global influence contexts and positive/negative sample pairs for a batch of nodes.

        Args:
            batch: List of node indices.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Positive sample pairs and negative sample pairs.
        """
        rand = random.Random()
        pos_pairs = []
        neg_pairs = []
        for raw_node in batch:
            node = int(raw_node)
            r_neighbors = (
                self.r_hop_out_neighbors(node) if self.global_size > 0 else []
            )
            for _ in range(self.walks_per_node):
                context = []
                if self.local_size > 0:
                    context.extend(self.local_context(node, self.local_size, rand))
                if self.global_size > 0:
                    context.extend(
                        self.global_context(r_neighbors, self.global_size, rand)
                    )
                context_set = set(context)
                context_set.discard(node)
                for target in context_set:
                    pos_pairs.append([node, target])
                    for _ in range(self.num_negative_samples):
                        negative = self._sample_negative(node, target, rand)
                        if negative is not None:
                            neg_pairs.append([node, negative])
        return (
            torch.tensor(pos_pairs, dtype=torch.long).reshape(-1, 2),
            torch.tensor(neg_pairs, dtype=torch.long).reshape(-1, 2),
        )

    def loss(self, pos_rw, neg_rw):
        """Compute the skip-gram negative sampling loss.

        Args:
            pos_rw: Positive sample pairs with shape (M, 2).
            neg_rw: Negative sample pairs with shape (N, 2).

        Returns:
            torch.Tensor: Loss value.
        """
        device = self.source_embedding.weight.device
        dtype = self.source_embedding.weight.dtype
        pos_rw = torch.as_tensor(pos_rw, dtype=torch.long, device=device)
        if pos_rw.numel() == 0:
            return torch.zeros((), dtype=dtype, device=device, requires_grad=True)
        pos_loss = -F.logsigmoid(
            (self.source_embedding(pos_rw[:, 0]) *
             self.target_embedding(pos_rw[:, 1])).sum(dim=-1)
        ).mean()
        neg_rw = torch.as_tensor(neg_rw, dtype=torch.long, device=device)
        if neg_rw.numel() == 0:
            return pos_loss
        neg_loss = -F.logsigmoid(
            -(self.source_embedding(neg_rw[:, 0]) *
              self.target_embedding(neg_rw[:, 1])).sum(dim=-1)
        ).mean()
        return pos_loss + neg_loss


def get_init_node_embed(graph: "IMGraph", num_epochs, device,
                        embedding_dim=50, context_length=10, alpha=0.5,
                        restart_prob=0.15, r_hop=5, walks_per_node=50,
                        num_negative_samples=5):
    """Train initial node embeddings following Algorithm 1 (PDW) of the ToupleGDD paper.

    Returns:
        torch.Tensor: Node embeddings with shape ``(num_nodes, 2 * embedding_dim)``,
        where the first half is the source embedding and the second half is the target embedding.
    """
    if num_epochs < 0:
        raise ValueError("num_epochs cannot be negative")
    if isinstance(device, str) and device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = PDWEmbedding(
        graph,
        embedding_dim=embedding_dim,
        context_length=context_length,
        alpha=alpha,
        restart_prob=restart_prob,
        r_hop=r_hop,
        walks_per_node=walks_per_node,
        num_negative_samples=num_negative_samples,
        sparse=True,
    ).to(device)

    if graph.num_nodes == 0 or num_epochs == 0 or not graph.edges:
        return model().detach().cpu().clone()

    loader = model.loader(batch_size=32, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)

    # The caller may be inside a torch.no_grad() context (e.g. during inference), so explicitly enable gradients here
    with torch.enable_grad():
        for _ in range(num_epochs):
            model.train()
            for pos_rw, neg_rw in loader:
                if pos_rw.numel() == 0:
                    continue
                optimizer.zero_grad()
                loss = model.loss(pos_rw.to(device), neg_rw.to(device))
                loss.backward()
                optimizer.step()

    return model().detach().cpu().clone()
