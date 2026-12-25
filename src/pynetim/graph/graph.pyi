"""Type stubs for C++ bindings of the graph structure (IMGraph / Edge)."""

from typing import List, Tuple, Dict, Set, Union, TYPE_CHECKING

if TYPE_CHECKING:
    pass

class Edge:
    """Edge object.

    Attributes:
        to: Target node.
        weight: Edge weight.
    """
    to: int
    weight: float

class IMGraph:
    """Graph structure class.

    Provides an efficient C++ graph implementation supporting directed/undirected graphs, edge weights, and other features.

    Attributes:
        num_nodes: Number of nodes.
        num_edges: Number of edges.
        directed: Whether the graph is directed.
        edges: Edge list and weights.
        original_to_internal: Mapping from original node IDs to internal IDs.
        internal_to_original: Mapping from internal node IDs to original IDs.
    """
    num_nodes: int
    num_edges: int
    directed: bool
    edges: Dict[Tuple[int, int], float]
    original_to_internal: Dict[int, int]
    internal_to_original: List[int]

    def __init__(
        self,
        edges: List[Tuple[int, int]] | List[Tuple[int, int, float]],
        weights: Union[float, List[float], None] = None,
        directed: bool = True,
        renumber: bool = True,
        num_nodes: int | None = None,
    ) -> None:
        """Build a graph from an edge list.

        The provided edge list must have consecutive node IDs starting from 0; if not, set renumber=True.

        Args:
            edges: Edge list, each element is a (u, v) or (u, v, weight) tuple.
            weights: Edge weights. If a list, specifies the weight of each edge; if a float, applies a uniform weight; defaults to None (use the weights from the 3-tuples or 1.0).
            directed: Whether the graph is directed; defaults to True.
            renumber: Whether to renumber nodes. If True, renumbers nodes as consecutive integers starting from 0. Defaults to True.
            num_nodes: Total number of nodes, used to represent isolated nodes; defaults to None (inferred from edges).
        """
        ...

    def add_edge(self, u: int, v: int, w: float = 1.0) -> None:
        """Add a weighted edge.

        Args:
            u: Source node.
            v: Target node.
            w: Edge weight; defaults to 1.0.
        """
        ...

    def add_edges(self, edges: List[Tuple[int, int]], weights: List[float] = ...) -> None:  # noqa: E501
        """Add edges in batch.

        Args:
            edges: Edge list, each element is a (u, v) tuple.
            weights: List of edge weights.
        """
        ...

    def update_edge_weight(self, u: int, v: int, w: float) -> None:
        """Update the weight of an existing edge.

        Args:
            u: Source node.
            v: Target node.
            w: New edge weight.
        """
        ...

    def remove_edge(self, u: int, v: int) -> None:
        """Remove an edge.

        Args:
            u: Source node.
            v: Target node.
        """
        ...

    def remove_edges(self, edges: List[Tuple[int, int]]) -> None:
        """Remove edges in batch.

        Args:
            edges: Edge list, each element is a (u, v) tuple.
        """
        ...

    def out_neighbors(self, u: int) -> List[int]:
        """Return the outgoing neighbors of a node.

        Args:
            u: Node ID.

        Returns:
            List[int]: List of outgoing neighbor node IDs.
        """
        ...

    def out_neighbors_with_weights(self, u: int) -> List[Tuple[int, float]]:
        """Return the outgoing neighbors and weights of a node.

        Args:
            u: Node ID.

        Returns:
            List[Tuple[int, float]]: List of (neighbor, weight) tuples.
        """
        ...

    def out_neighbors_arrays(self, u: int) -> Tuple[List[int], List[float]]:
        """Return the outgoing neighbors of a node (array format).

        Args:
            u: Node ID.

        Returns:
            Tuple[List[int], List[float]]: Two parallel arrays (targets, weights), with O(1) access per element.
        """
        ...

    def in_neighbors(self, u: int) -> List[int]:
        """Return the incoming neighbors of a node.

        Args:
            u: Node ID.

        Returns:
            List[int]: List of incoming neighbor node IDs.
        """
        ...

    def out_degree(self, u: int) -> int:
        """Return the out-degree of a node.

        Args:
            u: Node ID.

        Returns:
            int: Out-degree.
        """
        ...

    def in_degree(self, u: int) -> int:
        """Return the in-degree of a node.

        Args:
            u: Node ID.

        Returns:
            int: In-degree.
        """
        ...

    def degree(self, u: int) -> int:
        """Return the degree of a node.

        Args:
            u: Node ID.

        Returns:
            int: Degree.
        """
        ...

    def get_all_degrees(self) -> List[int]:
        """Return the degree list of all nodes.

        Returns:
            List[int]: Degree list.
        """
        ...

    def get_all_in_degrees(self) -> List[int]:
        """Return the in-degree list of all nodes.

        Returns:
            List[int]: In-degree list.
        """
        ...

    def get_all_out_degrees(self) -> List[int]:
        """Return the out-degree list of all nodes.

        Returns:
            List[int]: Out-degree list.
        """
        ...

    def batch_out_degree(self, nodes: List[int]) -> List[int]:
        """Return the out-degrees of the specified nodes in batch.

        Args:
            nodes: List of node IDs.

        Returns:
            List[int]: Out-degree list.
        """
        ...

    def batch_in_degree(self, nodes: List[int]) -> List[int]:
        """Return the in-degrees of the specified nodes in batch.

        Args:
            nodes: List of node IDs.

        Returns:
            List[int]: In-degree list.
        """
        ...

    def batch_degree(self, nodes: List[int]) -> List[int]:
        """Return the degrees of the specified nodes in batch.

        Args:
            nodes: List of node IDs.

        Returns:
            List[int]: Degree list.
        """
        ...

    def batch_out_neighbors(self, nodes: List[int]) -> List[List[int]]:
        """Return the outgoing neighbors of the specified nodes in batch.

        Args:
            nodes: List of node IDs.

        Returns:
            List[List[int]]: List of outgoing neighbor node IDs for each node.
        """
        ...

    def batch_out_neighbors_with_weights(self, nodes: List[int]) -> List[List[Tuple[int, float]]]:
        """Return the outgoing neighbors and weights of the specified nodes in batch.

        Args:
            nodes: List of node IDs.

        Returns:
            List[List[Tuple[int, float]]]: List of (neighbor, weight) tuples for each node.
        """
        ...

    def batch_get_edge_weight(self, edges: List[Tuple[int, int]], default_value: float = 0.0, raise_on_missing: bool = False) -> List[float]:
        """Return the weights of the specified edges in batch.

        Args:
            edges: Edge list, each element is a (u, v) tuple.
            default_value: Default return value when an edge does not exist; defaults to 0.0. Ignored when raise_on_missing=True.
            raise_on_missing: Whether to raise an exception when an edge does not exist; defaults to False.

        Returns:
            List[float]: Weight list.

        Raises:
            RuntimeError: Raised when raise_on_missing=True and an edge does not exist.
        """
        ...

    def get_adj_list(self) -> List[List[Edge]]:
        """Return the full adjacency list.

        Returns:
            List[List[Edge]]: List of lists of Edge objects.
        """
        ...

    def get_adj_list_py(self) -> List[List[Tuple[int, float]]]:
        """Return the adjacency list in a Python-friendly format.

        Returns:
            List[List[Tuple[int, float]]]: List of lists of (neighbor, weight) tuples.
        """
        ...

    def get_adj_matrix(self) -> List[List[float]]:
        """Return the dense adjacency matrix.

        Returns:
            List[List[float]]: Adjacency matrix.
        """
        ...

    def get_adj_matrix_sparse(self) -> List[Tuple[int, int, float]]:
        """Return the sparse adjacency matrix.

        Returns:
            List[Tuple[int, int, float]]: List of (u, v, weight) tuples.
        """
        ...

    def get_edge_weight(self, u: int, v: int) -> float:
        """Get the weight of an edge. Raises an exception if the edge does not exist.

        Args:
            u: Source node.
            v: Target node.

        Returns:
            float: Edge weight.

        Raises:
            RuntimeError: The edge does not exist.
        """
        ...

    def has_edge(self, u: int, v: int) -> bool:
        """Check whether an edge exists.

        Args:
            u: Source node.
            v: Target node.

        Returns:
            bool: True if the edge exists, otherwise False.
        """
        ...

    def __repr__(self) -> str: ...
