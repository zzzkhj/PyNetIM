"""Graph conversion and graph analysis utility functions."""

import re
from pathlib import Path
from typing import Union, Optional, Tuple

import numpy as np

from pynetim.graph import IMGraph



def compute_sir_beta(
    graph: "IMGraph",
    gamma: float = 0.1,
    c: float = 1.3
) -> Tuple[float, float]:
    """Compute the infection rate β of the SIR model.

    The infection rate is computed based on the Configuration Model Approximation.

    Formulas:
        β_c = γ · <k> / <k²>
        β = c · β_c

    where:
        - <k>: mean degree
        - <k²>: mean squared degree
        - γ: recovery rate
        - c: scaling coefficient

    Args:
        graph: Graph object.
        gamma: Recovery rate. Defaults to 0.1.
        c: Scaling coefficient. Defaults to 1.3.
            - c < 1: no outbreak
            - c = 1: critical state
            - c > 1: outbreak

    Returns:
        tuple[float, float]: (beta, beta_c): infection rate and critical infection rate.

    Example:
        >>> from pynetim.utils import generate_er_graph, compute_sir_beta
        >>> g = generate_er_graph(n=100, p=0.1, random_seed=42)
        >>> beta, beta_c = compute_sir_beta(g, gamma=0.1, c=1.3)
        >>> print(f"infection rate: {beta:.4f}, critical infection rate: {beta_c:.4f}")

    References:
        Pastor-Satorras, R., Castellano, C., Van Mieghem, P., & Vespignani, A. (2015).
        Epidemic processes in complex networks. Reviews of Modern Physics, 87(3), 925.
    """
    if graph.num_nodes == 0:
        raise ValueError("Graph is empty; cannot compute infection rate")
    if gamma <= 0 or not np.isfinite(gamma):
        raise ValueError(f"gamma must be a positive finite number, got: {gamma}")
    if c <= 0 or not np.isfinite(c):
        raise ValueError(f"c must be a positive finite number, got: {c}")

    degrees = np.array(graph.batch_out_degree(list(range(graph.num_nodes))))

    k_mean = degrees.mean()
    k2_mean = (degrees ** 2).mean()

    if degrees.size == 0 or k2_mean == 0:
        raise ValueError("Mean squared degree of the graph is 0; cannot compute infection rate")

    beta_c = gamma * k_mean / k2_mean
    beta = c * beta_c

    return beta, beta_c


def load_edgelist(
    filepath: Union[str, Path],
    directed: bool = True,
    renumber: bool = False,
    comment: Optional[str] = None,
    skip_lines: int = 0
) -> "IMGraph":
    """
    Construct an IMGraph from an edge list file.

    File format: each line is u v [weight], with whitespace/tab/comma as separators.
    The third column is optional and defaults to a weight of 1.0.

    Args:
        filepath: Path to the edge list file.
        directed: Whether the graph is directed. Defaults to True.
        renumber: Whether to renumber nodes to consecutive integers. Defaults to False.
        comment: Comment line prefix such as '#' or '%'. Defaults to None.
        skip_lines: Number of lines to skip at the start of the file. Defaults to 0.

    Returns:
        IMGraph: Constructed graph object.

    Example:
        File contents (edges.txt):
        0 1 0.5
        1 2 0.8
        2 3

        >>> g = load_edgelist("edges.txt")
        >>> g.num_nodes
        4
        >>> g.num_edges
        3
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    edges = []
    weights = []

    split_pattern = re.compile(r'[\s,\t]+')

    if isinstance(skip_lines, bool) or not isinstance(skip_lines, int) or skip_lines < 0:
        raise ValueError(f"skip_lines must be a non-negative integer, got: {skip_lines}")

    with open(filepath, 'r', encoding='utf-8') as f:
        for _ in range(skip_lines):
            if next(f, None) is None:
                break

        for line_num, line in enumerate(f, start=skip_lines + 1):
            line = line.strip()

            if not line:
                continue

            if comment and line.startswith(comment):
                continue

            parts = split_pattern.split(line)

            if len(parts) < 2:
                raise ValueError(f"Malformed line {line_num}: {line!r}")

            try:
                u = int(parts[0])
                v = int(parts[1])
                w = float(parts[2]) if len(parts) > 2 else 1.0
            except ValueError as e:
                raise ValueError(f"Failed to parse line {line_num}: {line!r}") from e

            edges.append((u, v))
            weights.append(w)

    return IMGraph(edges=edges, weights=weights, directed=directed, renumber=renumber)


def save_edgelist(
    graph: "IMGraph",
    filepath: Union[str, Path],
    delimiter: str = "\t",
    include_weight: bool = True
) -> None:
    """
    Save an IMGraph to an edge list file.

    Args:
        graph: Graph object.
        filepath: Output file path.
        delimiter: Delimiter. Defaults to a tab.
        include_weight: Whether to include the weight column. Defaults to True.

    Example:
        >>> g = IMGraph(edges=[(0, 1), (1, 2)], weights=[0.5, 0.8])
        >>> save_edgelist(g, "output.txt")
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        for u in range(graph.num_nodes):
            for neighbor, weight in graph.out_neighbors_with_weights(u):
                if include_weight:
                    f.write(f"{u}{delimiter}{neighbor}{delimiter}{weight}\n")
                else:
                    f.write(f"{u}{delimiter}{neighbor}\n")


def to_networkx(graph: "IMGraph"):
    """
    Convert an IMGraph to networkx.DiGraph or networkx.Graph.

    Args:
        graph: Graph object.

    Returns:
        networkx.DiGraph or networkx.Graph: Depends on whether the source graph is directed.

    Example:
        >>> g = IMGraph(edges=[(0, 1), (1, 2)], directed=True)
        >>> nx_g = to_networkx(g)
        >>> nx_g.number_of_nodes()
        3
    """
    import networkx as nx

    if graph.directed:
        G = nx.DiGraph()
    else:
        G = nx.Graph()

    G.add_nodes_from(range(graph.num_nodes))

    all_neighbors = graph.batch_out_neighbors_with_weights(list(range(graph.num_nodes)))

    for u, neighbors in enumerate(all_neighbors):
        for neighbor, weight in neighbors:
            G.add_edge(u, neighbor, weight=weight)

    return G


def to_igraph(graph: "IMGraph"):
    """
    Convert an IMGraph to igraph.Graph.

    Args:
        graph: Graph object.

    Returns:
        igraph.Graph: igraph graph object with edge weights stored in the 'weight' attribute.

    Example:
        >>> g = IMGraph(edges=[(0, 1), (1, 2)], directed=True)
        >>> ig_g = to_igraph(g)
        >>> ig_g.vcount()
        3
    """
    import igraph as ig

    edges = []
    weights = []

    all_neighbors = graph.batch_out_neighbors_with_weights(list(range(graph.num_nodes)))

    for u, neighbors in enumerate(all_neighbors):
        for neighbor, weight in neighbors:
            edges.append((u, neighbor))
            weights.append(weight)

    G = ig.Graph(n=graph.num_nodes, edges=edges, directed=graph.directed)
    G.es['weight'] = weights

    return G


def to_scipy_sparse(graph: "IMGraph", format: str = "csr"):
    """
    Convert an IMGraph to a scipy sparse matrix.

    Args:
        graph: Graph object.
        format: Sparse matrix format; one of 'csr', 'csc', 'coo', 'lil', 'dok'. Defaults to 'csr'.

    Returns:
        scipy.sparse.spmatrix: Sparse adjacency matrix where matrix[i, j] is the weight of edge (i, j).

    Example:
        >>> g = IMGraph(edges=[(0, 1), (1, 2)], weights=[0.5, 0.8], directed=True)
        >>> mat = to_scipy_sparse(g)
        >>> mat.toarray()
        array([[0. , 0.5, 0. ],
               [0. , 0. , 0.8],
               [0. , 0. , 0. ]])
    """
    import scipy.sparse as sp

    sparse_data = graph.get_adj_matrix_sparse()

    if not sparse_data:
        return sp.coo_matrix((graph.num_nodes, graph.num_nodes))

    rows = [e[0] for e in sparse_data]
    cols = [e[1] for e in sparse_data]
    data = [e[2] for e in sparse_data]

    mat = sp.coo_matrix((data, (rows, cols)), shape=(graph.num_nodes, graph.num_nodes))

    format = format.lower()
    if format == "csr":
        return mat.tocsr()
    elif format == "csc":
        return mat.tocsc()
    elif format == "lil":
        return mat.tolil()
    elif format == "dok":
        return mat.todok()
    else:
        return mat


def to_pyg(graph: "IMGraph"):
    """
    Convert an IMGraph to a PyTorch Geometric Data object.

    Args:
        graph: Graph object.

    Returns:
        torch_geometric.data.Data: PyG Data object containing edge_index and edge_attr (weights).

    Example:
        >>> g = IMGraph(edges=[(0, 1), (1, 2)], weights=[0.5, 0.8], directed=True)
        >>> pyg_g = to_pyg(g)
        >>> pyg_g.num_nodes
        3
    """
    import torch
    from torch_geometric.data import Data

    sparse_data = graph.get_adj_matrix_sparse()

    if not sparse_data:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 1), dtype=torch.float)
    else:
        edge_index = torch.tensor([[e[0], e[1]] for e in sparse_data], dtype=torch.long).t()
        edge_attr = torch.tensor([[e[2]] for e in sparse_data], dtype=torch.float)

    return Data(edge_index=edge_index, edge_attr=edge_attr, num_nodes=graph.num_nodes)


def from_networkx(graph, weight_attr: str = "weight", default_weight: float = 1.0) -> "IMGraph":
    """
    Create an IMGraph from a networkx.Graph or networkx.DiGraph.

    Args:
        graph: networkx graph object.
        weight_attr: Name of the edge weight attribute. Defaults to 'weight'.
        default_weight: Default weight value used when an edge has no weight attribute. Defaults to 1.0.

    Returns:
        IMGraph: Converted graph object.

    Example:
        >>> import networkx as nx
        >>> nx_g = nx.DiGraph()
        >>> nx_g.add_edge(0, 1, weight=0.5)
        >>> nx_g.add_edge(1, 2, weight=0.8)
        >>> g = from_networkx(nx_g)
        >>> g.num_nodes
        3
    """
    edges = []
    weights = []

    node_mapping = {node: idx for idx, node in enumerate(graph.nodes())}

    for u, v, data in graph.edges(data=True):
        edges.append((node_mapping[u], node_mapping[v]))
        weights.append(data.get(weight_attr, default_weight))

    return IMGraph(
        edges=edges,
        weights=weights,
        directed=graph.is_directed(),
        renumber=False,
        num_nodes=len(node_mapping),
    )


def from_igraph(graph, weight_attr: str = "weight", default_weight: float = 1.0) -> "IMGraph":
    """
    Create an IMGraph from an igraph.Graph.

    Args:
        graph: igraph graph object.
        weight_attr: Name of the edge weight attribute. Defaults to 'weight'.
        default_weight: Default weight value used when an edge has no weight attribute. Defaults to 1.0.

    Returns:
        IMGraph: Converted graph object.

    Example:
        >>> import igraph as ig
        >>> ig_g = ig.Graph(n=3, edges=[(0, 1), (1, 2)], directed=True)
        >>> ig_g.es['weight'] = [0.5, 0.8]
        >>> g = from_igraph(ig_g)
        >>> g.num_nodes
        3
    """
    edges = []
    weights = []

    if weight_attr in graph.edge_attributes():
        weights = graph.es[weight_attr]
    else:
        weights = [default_weight] * graph.ecount()

    edges = [e.tuple for e in graph.es]

    return IMGraph(
        edges=edges,
        weights=weights,
        directed=graph.is_directed(),
        renumber=False,
        num_nodes=graph.vcount(),
    )


def from_scipy_sparse(matrix, directed: bool = True) -> "IMGraph":
    """
    Create an IMGraph from a scipy sparse matrix.

    Args:
        matrix: scipy sparse matrix where matrix[i, j] is the weight of edge (i, j).
        directed: Whether the graph is directed. Defaults to True.

    Returns:
        IMGraph: Converted graph object.

    Example:
        >>> import scipy.sparse as sp
        >>> mat = sp.csr_matrix([[0, 0.5, 0], [0, 0, 0.8], [0, 0, 0]])
        >>> g = from_scipy_sparse(mat, directed=True)
        >>> g.num_nodes
        3
    """
    coo = matrix.tocoo()

    edges = list(zip(coo.row.tolist(), coo.col.tolist()))
    weights = coo.data.tolist()

    n_nodes = matrix.shape[0] if len(matrix.shape) > 0 else 0
    return IMGraph(edges=edges, weights=weights, directed=directed, renumber=False, num_nodes=n_nodes)


def from_pyg(data, default_weight: float = 1.0) -> "IMGraph":
    """
    Create an IMGraph from a PyTorch Geometric Data object.

    Args:
        data: torch_geometric.data.Data object.
        default_weight: Default weight value used when Data has no edge_attr. Defaults to 1.0.

    Returns:
        IMGraph: Converted graph object.

    Example:
        >>> import torch
        >>> from torch_geometric.data import Data
        >>> edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long).t()
        >>> edge_attr = torch.tensor([[0.5], [0.8]], dtype=torch.float)
        >>> pyg_data = Data(edge_index=edge_index, edge_attr=edge_attr, num_nodes=3)
        >>> g = from_pyg(pyg_data)
        >>> g.num_nodes
        3
    """
    edge_index_obj = getattr(data, "edge_index", None)
    if edge_index_obj is None or edge_index_obj.numel() == 0:
        edges = []
        edge_index = None
    else:
        edge_index = edge_index_obj.cpu().numpy()
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must have shape (2, E), got {edge_index.shape}")
        edges = list(zip(edge_index[0].tolist(), edge_index[1].tolist()))

    if hasattr(data, 'edge_attr') and data.edge_attr is not None:
        edge_attr = data.edge_attr.cpu().numpy()
        if edge_attr.ndim == 1:
            weights = edge_attr.tolist()
        elif edge_attr.ndim == 2 and edge_attr.shape[1] == 1:
            weights = edge_attr[:, 0].tolist()
        else:
            raise ValueError(
                f"edge_attr must be a weight tensor of shape (E,) or (E, 1), got {edge_attr.shape}"
            )
    else:
        weights = [default_weight] * len(edges)

    if len(weights) != len(edges):
        raise ValueError(
            f"edge_attr count ({len(weights)}) does not match edge count ({len(edges)})"
        )

    directed = True

    num_nodes = getattr(data, "num_nodes", None)
    if num_nodes is None:
        num_nodes = int(edge_index.max()) + 1 if edge_index is not None and edge_index.size > 0 else 0

    return IMGraph(
        edges=edges,
        weights=weights,
        directed=directed,
        renumber=False,
        num_nodes=int(num_nodes),
    )
