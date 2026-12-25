"""Random graph generators."""

import math
import random
from typing import Optional

from .graph import IMGraph


def _validate_random_seed(random_seed: Optional[int]) -> None:
    if random_seed is not None and (
        isinstance(random_seed, bool)
        or not isinstance(random_seed, int)
        or random_seed < 0
    ):
        raise ValueError("random_seed must be a non-negative integer or None")


def generate_er_graph(
    n: int,
    p: float,
    directed: bool = True,
    random_seed: Optional[int] = None
) -> "IMGraph":
    """Generate an Erdős-Rényi random graph (G(n, p) model).

    Each pair of nodes is connected by an edge with probability p.

    Args:
        n: Number of nodes.
        p: Edge connection probability in [0, 1].
        directed: Whether the graph is directed. Defaults to True.
        random_seed: Random seed for reproducibility.

    Returns:
        IMGraph: Generated random graph.

    Example:
        >>> from pynetim.graph import generate_er_graph
        >>> g = generate_er_graph(n=100, p=0.1, random_seed=42)
        >>> print(f"nodes: {g.num_nodes}, edges: {g.num_edges}")

    References:
        Erdős, P., & Rényi, A. (1959). On random graphs I.
        Publicationes Mathematicae, 6, 290-297.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got: {n}")
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f"Probability p must be in [0, 1], got: {p}")
    _validate_random_seed(random_seed)

    rng = random.Random(random_seed)
    edges = []

    if directed:
        for u in range(n):
            for v in range(n):
                if u != v and rng.random() < p:
                    edges.append((u, v))
    else:
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < p:
                    edges.append((u, v))

    return IMGraph(
        edges=edges,
        directed=directed,
        renumber=False,
        num_nodes=n,
    )


def generate_ba_graph(
    n: int,
    m: int,
    directed: bool = True,
    random_seed: Optional[int] = None
) -> "IMGraph":
    """Generate a Barabási-Albert scale-free network.

    Generates a network with a power-law degree distribution via preferential attachment.

    Args:
        n: Final number of nodes, which must be at least 2.
        m: Number of edges added per new node, which must satisfy 1 <= m < n.
        directed: Whether the graph is directed. Defaults to True.
        random_seed: Random seed for reproducibility.

    Returns:
        IMGraph: Generated scale-free network.

    Example:
        >>> from pynetim.graph import generate_ba_graph
        >>> g = generate_ba_graph(n=100, m=3, random_seed=42)
        >>> print(f"nodes: {g.num_nodes}, edges: {g.num_edges}")

    References:
        Barabási, A. L., & Albert, R. (1999). Emergence of scaling in random networks.
        Science, 286(5439), 509-512.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError(f"n must be an integer greater than or equal to 2, got: {n}")
    if isinstance(m, bool) or not isinstance(m, int) or m < 1:
        raise ValueError(f"m must be a positive integer, got: {m}")
    if m >= n:
        raise ValueError(f"m ({m}) must be less than n ({n})")
    _validate_random_seed(random_seed)

    rng = random.Random(random_seed)
    edges = []
    degrees = [0] * n
    total_degree = 0

    for v in range(1, m + 1):
        for u in range(v):
            edges.append((u, v))
            degrees[u] += 1
            degrees[v] += 1
            total_degree += 2

    for v in range(m + 1, n):
        targets = set()
        while len(targets) < m:
            r = rng.random() * total_degree
            cumsum = 0
            for u in range(v):
                cumsum += degrees[u]
                if cumsum >= r:
                    if u not in targets:
                        targets.add(u)
                    break

        for u in targets:
            edges.append((u, v))
            degrees[u] += 1
            degrees[v] += 1
            total_degree += 2

    return IMGraph(
        edges=edges,
        directed=directed,
        renumber=False,
        num_nodes=n,
    )


def generate_ws_graph(
    n: int,
    k: int,
    beta: float,
    directed: bool = True,
    random_seed: Optional[int] = None
) -> "IMGraph":
    """Generate a Watts-Strogatz small-world network.

    Starts from a ring lattice and rewires edges with probability beta.

    Args:
        n: Number of nodes.
        k: Number of neighbors per node (must be even and 0 <= k < n).
        beta: Rewiring probability in [0, 1].
            - beta=0: regular network
            - beta=1: random network
            - beta~0.1: small-world network
        directed: Whether the graph is directed. Defaults to True.
        random_seed: Random seed for reproducibility.

    Returns:
        IMGraph: Generated small-world network.

    Example:
        >>> from pynetim.graph import generate_ws_graph
        >>> g = generate_ws_graph(n=100, k=4, beta=0.1, random_seed=42)
        >>> print(f"nodes: {g.num_nodes}, edges: {g.num_edges}")

    References:
        Watts, D. J., & Strogatz, S. H. (1998). Collective dynamics of 'small-world' networks.
        Nature, 393(6684), 440-442.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got: {n}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 0 or k % 2 != 0:
        raise ValueError(f"k ({k}) must be a non-negative even integer")
    if k >= n:
        raise ValueError(f"k ({k}) must be less than n ({n})")
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError(f"beta must be in [0, 1], got: {beta}")
    _validate_random_seed(random_seed)

    rng = random.Random(random_seed)
    edges = set()

    half_k = k // 2
    for u in range(n):
        for j in range(1, half_k + 1):
            v = (u + j) % n
            edges.add((u, v))

    for u in range(n):
        for j in range(1, half_k + 1):
            v = (u + j) % n
            if rng.random() < beta and (u, v) in edges:
                candidates = [
                    x for x in range(n)
                    if x != u and (u, x) not in edges and (x, u) not in edges
                ]
                if not candidates:
                    continue
                edges.remove((u, v))
                new_v = rng.choice(candidates)
                edges.add((u, new_v))

    return IMGraph(
        edges=list(edges),
        directed=directed,
        renumber=False,
        num_nodes=n,
    )
