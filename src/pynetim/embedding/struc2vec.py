"""Struc2Vec graph embedding algorithm."""

import math
import random
from collections import deque
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pynetim.graph import IMGraph

from .base import BaseEmbedding


def _dtw_distance(seq_a: list, seq_b: list, dist_func=None) -> float:
    """Compute the DTW distance between two sequences.

    Implemented with dynamic programming; supports both compact (degree-frequency pairs)
    and regular (degree lists) formats.

    Args:
        seq_a: Sequence A.
        seq_b: Sequence B.
        dist_func: Element-wise distance function. Defaults to _cost_max.

    Returns:
        float: DTW distance.
    """
    if dist_func is None:
        dist_func = _cost_max

    n = len(seq_a)
    m = len(seq_b)
    if n == 0 or m == 0:
        return float('inf')

    dtw = np.full((n + 1, m + 1), float('inf'))
    dtw[0][0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = dist_func(seq_a[i - 1], seq_b[j - 1])
            dtw[i][j] = cost + min(dtw[i - 1][j], dtw[i][j - 1], dtw[i - 1][j - 1])

    return float(dtw[n][m])


def _cost(a: float, b: float) -> float:
    """Compute the distance between two degree values (regular mode).

    Args:
        a: Degree value a.
        b: Degree value b.

    Returns:
        float: Distance value.
    """
    ep = 0.5
    m = max(a, b) + ep
    mi = min(a, b) + ep
    return (m / mi) - 1


def _cost_max(a: tuple, b: tuple) -> float:
    """Compute the distance between two degree-frequency pairs (compact mode).

    Args:
        a: (degree, frequency) pair.
        b: (degree, frequency) pair.

    Returns:
        float: Distance value.
    """
    ep = 0.5
    m = max(a[0], b[0]) + ep
    mi = min(a[0], b[0]) + ep
    return ((m / mi) - 1) * max(a[1], b[1])


class Struc2Vec(BaseEmbedding):
    """Struc2Vec graph node embedding algorithm.

    A structural similarity based graph embedding algorithm. It captures structural
    equivalence of nodes by building a multilayer context graph, so two nodes with
    similar local structure receive similar embeddings even if they are far apart
    in the network.

    Algorithm flow:
        1. Compute ordered degree sequences of each layer's neighborhood for each node
        2. Use DTW to compute structural distances between node pairs
        3. Build a multilayer context graph (each layer connects structurally similar node pairs)
        4. Perform random walks on the multilayer graph (intra-layer moves + inter-layer switches)
        5. Train node embeddings using Skip-gram

    Attributes:
        graph: Input graph object.
        dimensions: Embedding dimensions.
        stay_prob: Intra-layer stay probability. Defaults to 0.3.
        opt1_compact: Whether to use the compact degree sequence optimization. Defaults to True.
        opt2_reduce_sim_calc: Whether to reduce similarity computation. Defaults to True.
        opt3_num_layers: Maximum number of layers to compute; None means determined automatically. Defaults to None.
        embeddings: Learned node embedding matrix.

    Example:
        >>> from pynetim import IMGraph
        >>> from pynetim.embedding import Struc2Vec
        >>>
        >>> graph = IMGraph(edges, weights=0.3)
        >>> model = Struc2Vec(graph, dimensions=64)
        >>> model.train()
        >>> embeddings = model.get_all_embeddings()

    References:
        Ribeiro, L. F. R., Saverese, P. H. P., & Figueiredo, D. R. (2017).
        struc2vec: Learning Node Representations from Structural Identity.
        KDD, 385-394.
    """

    def __init__(
        self,
        graph: 'IMGraph',
        dimensions: int = 128,
        walk_length: int = 80,
        num_walks: int = 10,
        stay_prob: float = 0.3,
        opt1_compact: bool = True,
        opt2_reduce_sim_calc: bool = True,
        opt3_num_layers: Optional[int] = None,
        random_seed: Optional[int] = None,
    ):
        """Initialize the Struc2Vec model.

        Args:
            graph: IMGraph graph object.
            dimensions: Embedding dimensions. Defaults to 128.
            walk_length: Length of each random walk. Defaults to 80.
            num_walks: Number of walks per node. Defaults to 10.
            stay_prob: Intra-layer stay probability (1 - stay_prob is the inter-layer switch probability). Defaults to 0.3.
            opt1_compact: Whether to use compact degree sequences (degree-frequency pairs) to reduce DTW computation. Defaults to True.
            opt2_reduce_sim_calc: Whether to only compute distances between node pairs with similar degrees. Defaults to True.
            opt3_num_layers: Maximum number of layers to compute; None means determined automatically (graph diameter). Defaults to None.
            random_seed: Random seed. Defaults to None (use the global seed).
        """
        super().__init__(graph, dimensions, walk_length, num_walks, random_seed)

        if isinstance(stay_prob, bool) or not isinstance(stay_prob, (int, float)) or not math.isfinite(stay_prob) or not 0 <= stay_prob <= 1:
            raise ValueError(f"stay_prob must be in [0, 1], got: {stay_prob}")
        if opt3_num_layers is not None and (
            isinstance(opt3_num_layers, bool) or not isinstance(opt3_num_layers, int) or opt3_num_layers < 0
        ):
            raise ValueError(f"opt3_num_layers must be a non-negative integer or None, got: {opt3_num_layers}")

        self.stay_prob = stay_prob
        self.opt1_compact = opt1_compact
        self.opt2_reduce_sim_calc = opt2_reduce_sim_calc
        self.opt3_num_layers = opt3_num_layers

        self._degree_list: Dict[int, Dict[int, list]] = {}
        self._distances: Dict[Tuple[int, int], Dict[int, float]] = {}
        self._layers_adj: Dict[int, Dict[int, List[int]]] = {}
        self._layers_distances: Dict[int, Dict[Tuple[int, int], float]] = {}
        self._layers_alias: Dict[int, Dict[int, np.ndarray]] = {}
        self._layers_accept: Dict[int, Dict[int, np.ndarray]] = {}
        self._average_weight: Dict[int, float] = {}
        self._gamma: Dict[int, Dict[int, int]] = {}

    def _compute_ordered_degree_list(self) -> None:
        """Compute ordered degree sequences of each layer's neighborhood for every node."""
        self._degree_list = {}
        num_nodes = self.graph.num_nodes

        for v in range(num_nodes):
            self._degree_list[v] = self._get_ordered_degree_list_node(v)

    def _get_ordered_degree_list_node(self, root: int) -> Dict[int, list]:
        """Compute ordered degree sequences of each layer's neighborhood for a single node using BFS.

        Args:
            root: Root node.

        Returns:
            Dict[int, list]: Ordered degree sequences per layer.
        """
        max_layer = self.opt3_num_layers if self.opt3_num_layers is not None else float('inf')
        ordered_degree_dict = {}
        visited = [False] * self.graph.num_nodes
        queue = deque()
        level = 0

        queue.append(root)
        visited[root] = True

        while queue and level <= max_layer:
            count = len(queue)

            if self.opt1_compact:
                degree_freq = {}
            else:
                degree_list = []

            while count > 0:
                node = queue.popleft()
                degree = len(list(self.graph.out_neighbors(node)))

                if self.opt1_compact:
                    degree_freq[degree] = degree_freq.get(degree, 0) + 1
                else:
                    degree_list.append(degree)

                for neighbor in self.graph.out_neighbors(node):
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)

                count -= 1

            if self.opt1_compact:
                ordered_list = sorted([(d, f) for d, f in degree_freq.items()])
            else:
                ordered_list = sorted(degree_list)

            ordered_degree_dict[level] = ordered_list
            level += 1

        return ordered_degree_dict

    def _create_degree_vectors(self) -> Dict[int, dict]:
        """Create degree vectors to optimize similarity computation.

        Returns:
            Dict[int, dict]: Degree vector dictionary.
        """
        degrees = {}
        degrees_sorted = set()
        num_nodes = self.graph.num_nodes

        for v in range(num_nodes):
            degree = len(list(self.graph.out_neighbors(v)))
            degrees_sorted.add(degree)
            if degree not in degrees:
                degrees[degree] = {}
                degrees[degree]['vertices'] = []
            degrees[degree]['vertices'].append(v)

        degrees_sorted = sorted(degrees_sorted)

        for index, degree in enumerate(degrees_sorted):
            if index > 0:
                degrees[degree]['before'] = degrees_sorted[index - 1]
            if index < len(degrees_sorted) - 1:
                degrees[degree]['after'] = degrees_sorted[index + 1]

        return degrees

    def _get_vertices(
        self, v: int, degree_v: int, degrees: Dict[int, dict], num_nodes: int
    ) -> List[int]:
        """Get the list of nodes with degrees close to node v (optimization: reduce DTW computation).

        Args:
            v: Target node.
            degree_v: Degree of the target node.
            degrees: Degree vector dictionary.
            num_nodes: Total number of nodes in the graph.

        Returns:
            List[int]: List of candidate nodes.
        """
        max_selected = 2 * math.log(num_nodes, 2)
        vertices = []
        c_v = 0

        try:
            for v2 in degrees[degree_v]['vertices']:
                if v != v2:
                    vertices.append(v2)
                    c_v += 1
                    if c_v > max_selected:
                        raise StopIteration

            degree_b = degrees[degree_v].get('before', -1)
            degree_a = degrees[degree_v].get('after', -1)

            if degree_b == -1 and degree_a == -1:
                raise StopIteration

            degree_now = self._verify_degrees(degrees, degree_v, degree_a, degree_b)

            while True:
                for v2 in degrees[degree_now]['vertices']:
                    if v != v2:
                        vertices.append(v2)
                        c_v += 1
                        if c_v > max_selected:
                            raise StopIteration

                if degree_now == degree_b:
                    degree_b = degrees.get(degree_b, {}).get('before', -1)
                else:
                    degree_a = degrees.get(degree_a, {}).get('after', -1)

                if degree_b == -1 and degree_a == -1:
                    raise StopIteration

                degree_now = self._verify_degrees(degrees, degree_v, degree_a, degree_b)

        except StopIteration:
            pass

        return vertices

    @staticmethod
    def _verify_degrees(
        degrees: Dict[int, dict], degree_v_root: int, degree_a: int, degree_b: int
    ) -> int:
        """Choose the adjacent degree closer to the root node's degree.

        Args:
            degrees: Degree vector dictionary.
            degree_v_root: Degree of the root node.
            degree_a: Larger adjacent degree.
            degree_b: Smaller adjacent degree.

        Returns:
            int: Chosen degree value.
        """
        if degree_b == -1:
            return degree_a
        elif degree_a == -1:
            return degree_b
        elif abs(degree_b - degree_v_root) < abs(degree_a - degree_v_root):
            return degree_b
        else:
            return degree_a

    def _compute_structural_distances(self) -> None:
        """Compute structural distances between node pairs."""
        self._compute_ordered_degree_list()

        dist_func = _cost_max if self.opt1_compact else _cost

        if self.opt2_reduce_sim_calc:
            degrees = self._create_degree_vectors()
            num_nodes = self.graph.num_nodes
            vertices_to_compare = {}
            for v in range(num_nodes):
                degree_v = len(list(self.graph.out_neighbors(v)))
                vertices_to_compare[v] = self._get_vertices(v, degree_v, degrees, num_nodes)
        else:
            vertices_to_compare = {}
            for v in range(self.graph.num_nodes):
                vertices_to_compare[v] = [vd for vd in range(self.graph.num_nodes) if vd > v]

        self._distances = {}
        for v1, nbs in vertices_to_compare.items():
            lists_v1 = self._degree_list[v1]
            for v2 in nbs:
                lists_v2 = self._degree_list[v2]
                max_layer = min(len(lists_v1), len(lists_v2))
                self._distances[v1, v2] = {}

                for layer in range(max_layer):
                    dist = _dtw_distance(lists_v1[layer], lists_v2[layer], dist_func)
                    self._distances[v1, v2][layer] = dist

        self._consolidate_distances()

    def _consolidate_distances(self, start_layer: int = 1) -> None:
        """Accumulate structural distances: layer k distance = layer k raw distance + layer k-1 accumulated distance.

        Args:
            start_layer: Layer at which accumulation starts. Defaults to 1.
        """
        for vertices, layers in self._distances.items():
            keys_layers = sorted(layers.keys())
            actual_start = min(len(keys_layers), start_layer)
            for _ in range(actual_start):
                keys_layers.pop(0)

            for layer in keys_layers:
                layers[layer] += layers[layer - 1]

    def _create_context_graph(self) -> None:
        """Build the multilayer context graph and compute transition probabilities."""
        layer_distances = {}
        layer_adj = {}

        for v_pair, layer_dist in self._distances.items():
            for layer, distance in layer_dist.items():
                vx = v_pair[0]
                vy = v_pair[1]

                layer_distances.setdefault(layer, {})
                layer_distances[layer][vx, vy] = distance

                layer_adj.setdefault(layer, {})
                layer_adj[layer].setdefault(vx, [])
                layer_adj[layer].setdefault(vy, [])
                layer_adj[layer][vx].append(vy)
                layer_adj[layer][vy].append(vx)

        self._layers_adj = layer_adj
        self._layers_distances = layer_distances

        self._compute_transition_probs()

    def _compute_transition_probs(self) -> None:
        """Compute intra-layer transition probabilities in the multilayer graph (using alias sampling)."""
        self._layers_alias = {}
        self._layers_accept = {}
        self._average_weight = {}
        self._gamma = {}

        for layer in self._layers_adj:
            neighbors = self._layers_adj[layer]
            layer_distances = self._layers_distances[layer]
            node_alias_dict = {}
            node_accept_dict = {}
            norm_weights = {}

            sum_weights = 0.0
            sum_edges = 0

            for v, v_neighbors in neighbors.items():
                e_list = []
                sum_w = 0.0

                for n in v_neighbors:
                    wd = layer_distances.get((v, n), layer_distances.get((n, v), 0))
                    w = math.exp(-float(wd)) if math.isfinite(wd) else 0.0
                    e_list.append(w)
                    sum_w += w

                if sum_w <= 0:
                    e_list = [1.0 / len(e_list)] * len(e_list)
                    sum_w = 1.0
                else:
                    e_list = [x / sum_w for x in e_list]
                norm_weights[v] = e_list
                accept, alias = self._create_alias_table(e_list)
                node_alias_dict[v] = alias
                node_accept_dict[v] = accept

                sum_weights += sum_w
                sum_edges += len(v_neighbors)

            self._average_weight[layer] = sum_weights / max(sum_edges, 1)

            self._gamma[layer] = {}
            for v, list_weights in norm_weights.items():
                num_neighbours = sum(1 for w in list_weights if w > self._average_weight[layer])
                self._gamma[layer][v] = num_neighbours

            self._layers_alias[layer] = node_alias_dict
            self._layers_accept[layer] = node_accept_dict

    def _create_alias_table(self, probs: list) -> Tuple[np.ndarray, np.ndarray]:
        """Create an alias sampling table.

        Args:
            probs: List of probabilities.

        Returns:
            Tuple[np.ndarray, np.ndarray]: (accept, alias) arrays.
        """
        n = len(probs)
        accept = np.zeros(n, dtype=np.float64)
        alias = np.zeros(n, dtype=np.int32)

        scaled = np.array(probs) * n
        small = []
        large = []

        for i, p in enumerate(scaled):
            if p < 1.0:
                small.append(i)
            else:
                large.append(i)

        while small and large:
            small_idx = small.pop()
            large_idx = large.pop()

            accept[small_idx] = scaled[small_idx]
            alias[small_idx] = large_idx

            scaled[large_idx] = scaled[large_idx] + scaled[small_idx] - 1.0

            if scaled[large_idx] < 1.0:
                small.append(large_idx)
            else:
                large.append(large_idx)

        while large:
            accept[large.pop()] = 1.0

        while small:
            accept[small.pop()] = 1.0

        return accept, alias

    def _alias_draw(self, layer: int, v: int) -> int:
        """Sample a neighbor from the given layer and node using alias sampling.

        Args:
            layer: Layer index.
            v: Node.

        Returns:
            int: Sampled neighbor node.
        """
        neighbors = self._layers_adj[layer][v]
        n = len(neighbors)
        if n == 0:
            return v

        kk = self._rng.randint(0, n - 1)
        if self._rng.random() < self._layers_accept[layer][v][kk]:
            return neighbors[kk]
        else:
            return neighbors[self._layers_alias[layer][v][kk]]

    def _prob_move_up(self, amount_neighbours: int) -> float:
        """Compute the probability of moving up one layer.

        Args:
            amount_neighbours: Number of neighbors of the current node in the current layer
                whose weight is above the average weight.

        Returns:
            float: Probability of moving up.
        """
        x = math.log(amount_neighbours + math.e)
        return x / (x + 1)

    def _do_walk(self, start_node: int) -> List[int]:
        """Perform a single random walk on the multilayer graph starting from the given node.

        Walk strategy:
            - With probability stay_prob, move within the same layer (choosing structurally similar neighbors)
            - With probability (1 - stay_prob), switch layers:
                - Decide whether to move up or down based on the neighbor count
                - Move up to a layer with a larger neighborhood structure
                - Move down to a layer with a smaller neighborhood structure

        Args:
            start_node: Starting node.

        Returns:
            List[int]: Walk path.
        """
        v = start_node
        layer = 0
        path = [v]

        while len(path) < self.walk_length:
            r = self._rng.random()

            if r < self.stay_prob:
                if (layer in self._layers_adj
                        and v in self._layers_adj[layer]
                        and self._layers_adj[layer][v]):
                    v = self._alias_draw(layer, v)
            else:
                r = self._rng.random()
                gamma_v = self._gamma.get(layer, {}).get(v, 1)
                move_up_prob = self._prob_move_up(gamma_v)

                if r > move_up_prob:
                    if layer > 0:
                        layer -= 1
                else:
                    if (layer + 1) in self._layers_adj and v in self._layers_adj[layer + 1]:
                        layer += 1

            # Record the current node at every step so path length strictly grows (no infinite loop even when stay_prob=0)
            path.append(v)

        return path

    def train(
        self,
        window_size: int = 10,
        min_count: int = 1,
        epochs: int = 5,
        learning_rate: float = 0.025,
        negative_samples: int = 5,
        backend: str = 'auto',
    ) -> None:
        """Train the Struc2Vec model.

        Args:
            window_size: Context window size. Defaults to 10.
            min_count: Nodes appearing fewer times than this are ignored. Defaults to 1.
            epochs: Number of training epochs. Defaults to 5.
            learning_rate: Initial learning rate. Defaults to 0.025.
            negative_samples: Number of negative samples. Defaults to 5.
            backend: Backend implementation; supports 'auto', 'gensim', 'pytorch'.
                     'auto' prefers gensim and falls back to pytorch if unavailable. Defaults to 'auto'.
        """
        self._compute_structural_distances()
        self._create_context_graph()
        self._generate_walks()
        self._train_skipgram(window_size, min_count, epochs, learning_rate, negative_samples, backend)
