"""Graph edge weight setter utilities."""

import math
import random
from typing import Dict, List, Literal, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .graph import IMGraph


def set_edge_weights(
    graph: "IMGraph",
    weight_type: Literal["const", "tv", "uniform", "wc"],
    *,
    const_value: float = 0.01,
    tv_values: List[float] = None,
    uniform_low: float = 0.001,
    uniform_high: float = 0.1,
    random_seed: Optional[int] = None,
) -> None:
    """Set edge weights for a graph.

    Args:
        graph: Graph object.
        weight_type: Weight type:
            - "const": constant weight
            - "tv": randomly chosen from a list
            - "uniform": uniform random distribution
            - "wc": WC model, weight = 1 / in-degree
        const_value: Constant weight value, used only when weight_type="const". Defaults to 0.01.
        tv_values: Optional list of candidate weights, used only when weight_type="tv". Defaults to [0.001, 0.01, 0.1].
        uniform_low: Lower bound of the uniform distribution, used only when weight_type="uniform". Defaults to 0.001.
        uniform_high: Upper bound of the uniform distribution, used only when weight_type="uniform". Defaults to 0.1.
        random_seed: Random seed, effective only for "tv"/"uniform". Defaults to None.

    Raises:
        ValueError: Raised when arguments are invalid.

    Example:
        >>> from pynetim.graph import generate_er_graph, set_edge_weights
        >>> g = generate_er_graph(n=100, p=0.1)
        >>> set_edge_weights(g, "const", const_value=0.1)
        >>> set_edge_weights(g, "wc")
    """
    if tv_values is None:
        tv_values = [0.001, 0.01, 0.1]

    weight_type = weight_type.lower()

    _validate_random_seed(random_seed)

    if weight_type == "const":
        set_const_weights(graph, const_value)
    elif weight_type == "tv":
        set_tv_weights(graph, tv_values, random_seed=random_seed)
    elif weight_type == "uniform":
        set_uniform_weights(graph, uniform_low, uniform_high, random_seed=random_seed)
    elif weight_type == "wc":
        set_wc_weights(graph)
    else:
        raise ValueError(
            f"Unsupported weight type: {weight_type}, options: const, tv, uniform, wc"
        )


def _validate_random_seed(random_seed: Optional[int]) -> None:
    if random_seed is not None and (
        isinstance(random_seed, bool)
        or not isinstance(random_seed, int)
        or random_seed < 0
    ):
        raise ValueError("random_seed must be a non-negative integer or None")


def set_const_weights(graph: "IMGraph", value: float) -> None:
    """Set constant edge weights.

    Args:
        graph: Graph object.
        value: Constant weight value.

    Raises:
        ValueError: Raised when the weight is not in (0, 1].

    Example:
        >>> from pynetim.graph import generate_er_graph, set_const_weights
        >>> g = generate_er_graph(n=100, p=0.1)
        >>> set_const_weights(g, value=0.1)
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f"Weight value must be in (0, 1], got: {value}")

    for (u, v) in graph.edges.keys():
        graph.update_edge_weight(u, v, value)


def set_tv_weights(
    graph: "IMGraph",
    values: List[float],
    random_seed: Optional[int] = None,
) -> None:
    """Randomly choose edge weights from a list.

    Args:
        graph: Graph object.
        values: List of candidate weight values.
        random_seed: Random seed. Defaults to None.

    Raises:
        ValueError: Raised when the value list is empty or a weight is not in (0, 1].

    Example:
        >>> from pynetim.graph import generate_er_graph, set_tv_weights
        >>> g = generate_er_graph(n=100, p=0.1)
        >>> set_tv_weights(g, values=[0.001, 0.01, 0.1], random_seed=42)
    """
    if not values:
        raise ValueError("Weight value list must not be empty")

    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < v <= 1:
            raise ValueError(f"Weight value must be in (0, 1], got: {v}")
    _validate_random_seed(random_seed)
    rng = random.Random(random_seed)

    for (u, v) in graph.edges.keys():
        weight = rng.choice(values)
        graph.update_edge_weight(u, v, weight)


def set_uniform_weights(
    graph: "IMGraph",
    low: float,
    high: float,
    random_seed: Optional[int] = None,
) -> None:
    """Set uniformly distributed edge weights.

    Args:
        graph: Graph object.
        low: Lower bound of the uniform distribution.
        high: Upper bound of the uniform distribution.
        random_seed: Random seed. Defaults to None.

    Raises:
        ValueError: Raised when arguments are invalid.

    Example:
        >>> from pynetim.graph import generate_er_graph, set_uniform_weights
        >>> g = generate_er_graph(n=100, p=0.1)
        >>> set_uniform_weights(g, low=0.01, high=0.5, random_seed=42)
    """
    if isinstance(low, bool) or not isinstance(low, (int, float)) or not math.isfinite(low) or not 0 < low <= 1:
        raise ValueError(f"Lower bound must be in (0, 1], got: {low}")
    if isinstance(high, bool) or not isinstance(high, (int, float)) or not math.isfinite(high) or not 0 < high <= 1:
        raise ValueError(f"Upper bound must be in (0, 1], got: {high}")
    if low >= high:
        raise ValueError(f"Lower bound ({low}) must be less than upper bound ({high})")
    _validate_random_seed(random_seed)
    rng = random.Random(random_seed)

    for (u, v) in graph.edges.keys():
        weight = rng.uniform(low, high)
        graph.update_edge_weight(u, v, weight)


def set_wc_weights(graph: "IMGraph") -> None:
    """Set WC model edge weights.

    Weight = 1 / in-degree.

    Args:
        graph: Graph object.

    Example:
        >>> from pynetim.graph import generate_er_graph, set_wc_weights
        >>> g = generate_er_graph(n=100, p=0.1)
        >>> set_wc_weights(g)
    """
    in_degrees = graph.get_all_in_degrees()

    for (u, v) in graph.edges.keys():
        in_deg = in_degrees[v]
        weight = 1.0 / in_deg
        graph.update_edge_weight(u, v, weight)


def set_edge_weights_dict(
    graph: "IMGraph", weight_dict: Dict[Tuple[int, int], float]
) -> None:
    """Set edge weights from a dictionary.

    Args:
        graph: Graph object.
        weight_dict: Mapping from (u, v) tuples to weights.

    Raises:
        ValueError: Raised when a weight is invalid or an edge does not exist.

    Example:
        >>> from pynetim.graph import generate_er_graph, set_edge_weights_dict
        >>> g = generate_er_graph(n=10, p=0.5, random_seed=42)
        >>> weights = {(0, 1): 0.1, (1, 2): 0.2, (2, 3): 0.3}
        >>> set_edge_weights_dict(g, weights)
    """
    validated = []
    num_nodes = graph.num_nodes
    for (u, v), weight in weight_dict.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 < weight <= 1:
            raise ValueError(f"Weight value must be in (0, 1], edge ({u}, {v}) weight: {weight}")
        if (
            not isinstance(u, int) or isinstance(u, bool)
            or not isinstance(v, int) or isinstance(v, bool)
            or not 0 <= u < num_nodes
            or not 0 <= v < num_nodes
            or not graph.has_edge(u, v)
        ):
            raise ValueError(f"Edge ({u}, {v}) does not exist in the graph")
        validated.append((u, v, weight))

    for u, v, weight in validated:
        graph.update_edge_weight(u, v, weight)
