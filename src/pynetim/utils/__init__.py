# -*- coding: utf-8 -*-
"""Utility functions module.

Provides general-purpose utility functions.
"""

from typing import Optional, List, Tuple, TYPE_CHECKING
from collections import deque
import heapq

if TYPE_CHECKING:
    from ..graph import IMGraph

from .graph_utils import (
    compute_sir_beta,
    load_edgelist,
    save_edgelist,
    to_networkx,
    to_igraph,
    to_scipy_sparse,
    to_pyg,
    from_networkx,
    from_igraph,
    from_scipy_sparse,
    from_pyg,
)

try:
    from ..graph.generators import (
        generate_er_graph,
        generate_ba_graph,
        generate_ws_graph,
    )
except ImportError:
    generate_er_graph = None
    generate_ba_graph = None
    generate_ws_graph = None

try:
    from .rr_utils import sample_rr_set_ic, sample_rr_set_lt, generate_rr_sets
    RR_UTILS_AVAILABLE = True
except ImportError:
    RR_UTILS_AVAILABLE = False


def renumber_edges(edges: List[Tuple[int, int]]) -> Tuple[List[Tuple[int, int]], dict, List[int]]:
    """Renumber nodes in an edge list to consecutive integers.

    Args:
        edges: Edge list, each element being a (u, v) tuple.

    Returns:
        Tuple[List[Tuple[int, int]], dict, List[int]]:
            - Renumbered edge list
            - Mapping from original node IDs to new node IDs
            - Mapping from new node IDs to original node IDs

    Example:
        >>> from pynetim.utils import renumber_edges
        >>> edges = [(10, 20), (20, 30), (30, 40)]
        >>> new_edges, mapping, reverse_mapping = renumber_edges(edges)
        >>> print(new_edges)  # [(0, 1), (1, 2), (2, 3)]
    """
    all_nodes = set()
    for u, v in edges:
        all_nodes.add(u)
        all_nodes.add(v)

    sorted_nodes = sorted(all_nodes)

    node_to_id = {node: i for i, node in enumerate(sorted_nodes)}
    id_to_node = sorted_nodes

    new_edges = [(node_to_id[u], node_to_id[v]) for u, v in edges]

    return new_edges, node_to_id, id_to_node


def shortest_path_length(
    graph: 'IMGraph',
    source: int,
    target: int,
    use_weight: bool = False
) -> Optional[float]:
    """Compute the shortest path length between two nodes.

    Args:
        graph: Graph object.
        source: Source node.
        target: Target node.
        use_weight: Whether to use edge weights when computing the shortest path.
            - False (default): use hop count (number of edges) as distance
            - True: use the sum of edge weights as distance

    Returns:
        Optional[float]: Shortest path length, or None if unreachable.
            - Returns an int (hop count) when use_weight=False
            - Returns a float (weight sum) when use_weight=True

    Example:
        >>> from pynetim.utils import shortest_path_length
        >>> # Hop-based
        >>> dist = shortest_path_length(graph, 0, 5, use_weight=False)
        >>> # Weight-based
        >>> dist = shortest_path_length(graph, 0, 5, use_weight=True)
    """
    if not isinstance(source, int) or isinstance(source, bool) or not isinstance(target, int) or isinstance(target, bool):
        raise TypeError("source and target must be integers")
    if not 0 <= source < graph.num_nodes or not 0 <= target < graph.num_nodes:
        raise ValueError(
            f"Node index out of range: source={source}, target={target}, num_nodes={graph.num_nodes}"
        )

    if source == target:
        return 0.0 if use_weight else 0

    if use_weight:
        return _dijkstra_shortest_path(graph, source, target)
    else:
        return _bfs_shortest_path(graph, source, target)


def _bfs_shortest_path(
    graph: 'IMGraph',
    source: int,
    target: int
) -> Optional[int]:
    """Compute the unweighted shortest path (hop count) using BFS.

    Args:
        graph: Graph object.
        source: Source node.
        target: Target node.

    Returns:
        Optional[int]: Shortest path hop count, or None if unreachable.
    """
    visited = {source}
    queue = deque([(source, 0)])

    while queue:
        node, dist = queue.popleft()

        for neighbor in graph.out_neighbors(node):
            if neighbor == target:
                return dist + 1

            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))

    return None


def _dijkstra_shortest_path(
    graph: 'IMGraph',
    source: int,
    target: int
) -> Optional[float]:
    """Compute the weighted shortest path using Dijkstra's algorithm.

    Args:
        graph: Graph object.
        source: Source node.
        target: Target node.

    Returns:
        Optional[float]: Sum of weights along the shortest path, or None if unreachable.
    """
    distances = {source: 0.0}
    heap = [(0.0, source)]
    visited = set()

    while heap:
        current_dist, node = heapq.heappop(heap)

        if node in visited:
            continue

        visited.add(node)

        if node == target:
            return current_dist

        neighbors, weights = graph.out_neighbors_arrays(node)

        for neighbor, weight in zip(neighbors, weights):
            if neighbor in visited:
                continue

            new_dist = current_dist + weight

            if neighbor not in distances or new_dist < distances[neighbor]:
                distances[neighbor] = new_dist
                heapq.heappush(heap, (new_dist, neighbor))

    return None


def all_pairs_shortest_path_length(
    graph: 'IMGraph',
    nodes: Optional[List[int]] = None,
    use_weight: bool = False
) -> dict:
    """Compute shortest path lengths between node pairs.

    Args:
        graph: Graph object.
        nodes: List of nodes to compute. If None, all nodes are used.
        use_weight: Whether to use edge weights.

    Returns:
        dict: Nested dictionary where distances[u][v] is the shortest path length from u to v.

    Example:
        >>> from pynetim.utils import all_pairs_shortest_path_length
        >>> distances = all_pairs_shortest_path_length(graph, nodes=[0, 1, 2])
        >>> print(distances[0][1])
    """
    if nodes is None:
        nodes = list(range(graph.num_nodes))

    distances = {}

    for source in nodes:
        distances[source] = {}
        for target in nodes:
            if source == target:
                distances[source][target] = 0.0 if use_weight else 0
            else:
                dist = shortest_path_length(graph, source, target, use_weight)
                distances[source][target] = dist

    return distances


__all__ = [
    'generate_er_graph',
    'generate_ba_graph',
    'generate_ws_graph',
    'compute_sir_beta',
    'load_edgelist',
    'save_edgelist',
    'to_networkx',
    'to_igraph',
    'to_scipy_sparse',
    'to_pyg',
    'from_networkx',
    'from_igraph',
    'from_scipy_sparse',
    'from_pyg',
    'renumber_edges',
    'shortest_path_length',
    'all_pairs_shortest_path_length',
]

if RR_UTILS_AVAILABLE:
    __all__.extend(['sample_rr_set_ic', 'sample_rr_set_lt', 'generate_rr_sets'])
