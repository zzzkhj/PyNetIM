"""Matplotlib-based plotting helpers for graphs, seeds, and diffusion results."""

from pathlib import Path
from typing import (
    Any,
    Iterable,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    TYPE_CHECKING,
    Union,
)

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from pynetim.graph import IMGraph

_LAYOUTS = ("spring", "circular", "kamada_kawai", "shell", "spectral", "random")


def _require_matplotlib():
    """Import matplotlib lazily and return the objects needed for plotting."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        from matplotlib.lines import Line2D
    except ImportError as exc:
        raise ImportError(
            "Visualization requires matplotlib. "
            "Install it with 'pip install pynetim[visualization]'."
        ) from exc
    return plt, Normalize, ScalarMappable, Line2D


def _validate_graph(graph: "IMGraph") -> None:
    """Validate that the plotting input is a non-empty IMGraph."""
    from ..graph import IMGraph

    if not isinstance(graph, IMGraph):
        raise TypeError("graph must be an IMGraph instance")
    if graph.num_nodes == 0:
        raise ValueError("Graph is empty; cannot plot")


def _validate_node_set(
    nodes: Optional[Iterable[int]],
    num_nodes: int,
    name: str,
) -> Set[int]:
    """Validate an iterable of node IDs and return a set of integers."""
    if nodes is None:
        return set()
    if isinstance(nodes, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of node IDs, not a string")

    try:
        node_list = list(nodes)
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of node IDs") from exc

    validated: Set[int] = set()
    for node in node_list:
        if isinstance(node, bool) or not isinstance(node, (int, np.integer)):
            raise TypeError(f"{name} must contain integer node IDs; got {node!r}")
        node_id = int(node)
        if node_id < 0 or node_id >= num_nodes:
            raise ValueError(f"{name} node {node_id} is out of range [0, {num_nodes})")
        validated.add(node_id)
    return validated


def _normalize_node_sizes(
    node_size: Union[float, Sequence[float]],
    num_nodes: int,
    seeds: Set[int],
    seed_scale: float,
) -> np.ndarray:
    """Normalize scalar or per-node sizes and apply seed highlighting scale."""
    if isinstance(seed_scale, bool) or not isinstance(seed_scale, (int, float, np.integer, np.floating)):
        raise TypeError("seed_scale must be a positive finite number")
    seed_scale_value = float(seed_scale)
    if not np.isfinite(seed_scale_value) or seed_scale_value <= 0:
        raise ValueError("seed_scale must be a positive finite number")

    if isinstance(node_size, bool):
        raise TypeError("node_size must be a positive number or a sequence of node sizes")
    if isinstance(node_size, (int, float, np.integer, np.floating)):
        sizes = np.full(num_nodes, float(node_size), dtype=float)
    elif isinstance(node_size, (str, bytes)):
        raise TypeError("node_size must be a positive number or a sequence of node sizes")
    else:
        try:
            sizes = np.asarray(list(node_size), dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError("node_size must be a positive number or a sequence of node sizes") from exc
        if sizes.shape != (num_nodes,):
            raise ValueError(f"node_size must have length {num_nodes}; got shape {sizes.shape}")

    if not np.all(np.isfinite(sizes)) or np.any(sizes <= 0):
        raise ValueError("node_size must contain positive finite values")

    if seeds:
        sizes[list(seeds)] *= seed_scale_value
    return sizes


def _normalize_node_values(
    node_values: Union[Sequence[float], Mapping[int, float]],
    num_nodes: int,
) -> np.ndarray:
    """Normalize scalar node values into a length-num_nodes float array."""
    if isinstance(node_values, Mapping):
        values = np.empty(num_nodes, dtype=float)
        for node in range(num_nodes):
            if node not in node_values:
                raise ValueError(f"node_values is missing node {node}")
            values[node] = node_values[node]
    elif isinstance(node_values, (str, bytes)):
        raise TypeError("node_values must be a sequence or mapping of numbers")
    else:
        try:
            if isinstance(node_values, np.ndarray):
                values = np.asarray(node_values, dtype=float)
            else:
                values = np.asarray(list(node_values), dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError("node_values must be a sequence or mapping of numbers") from exc
        if values.shape != (num_nodes,):
            raise ValueError(f"node_values must have length {num_nodes}; got shape {values.shape}")

    if not np.all(np.isfinite(values)):
        raise ValueError("node_values must contain finite numbers")
    return values


def _normalize_frequencies(
    frequencies: Optional[Sequence[float]],
    num_nodes: int,
) -> Optional[np.ndarray]:
    """Validate optional per-node activation frequencies."""
    if frequencies is None:
        return None
    if isinstance(frequencies, (str, bytes)):
        raise TypeError("frequencies must be a sequence of non-negative numbers")
    try:
        if isinstance(frequencies, np.ndarray):
            values = np.asarray(frequencies, dtype=float)
        else:
            values = np.asarray(list(frequencies), dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("frequencies must be a sequence of non-negative numbers") from exc
    if values.shape != (num_nodes,):
        raise ValueError(f"frequencies must have length {num_nodes}; got shape {values.shape}")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("frequencies must contain finite non-negative numbers")
    return values


def _normalize_labels(
    labels: Union[bool, Iterable[int], None],
    num_nodes: int,
) -> list:
    """Normalize label options into a sorted list of node IDs."""
    if labels is False or labels is None:
        return []
    if labels is True:
        return list(range(num_nodes))
    return sorted(_validate_node_set(labels, num_nodes, "labels"))


def _build_networkx_graph(graph: "IMGraph"):
    """Create a networkx graph for layout and edge drawing."""
    from ..utils.graph_utils import to_networkx

    return to_networkx(graph)


def _get_positions(
    nx_graph,
    num_nodes: int,
    pos: Optional[Mapping[int, Tuple[float, float]]],
    layout: str,
    layout_seed: Optional[int],
) -> np.ndarray:
    """Return validated node coordinates, using a supplied or computed layout."""
    if pos is not None:
        if not isinstance(pos, Mapping):
            raise TypeError("pos must be a mapping from node IDs to (x, y) coordinates")
        coords = []
        for node in range(num_nodes):
            if node not in pos:
                raise ValueError(f"pos is missing node {node}")
            try:
                coord = np.asarray(pos[node], dtype=float)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"pos[{node}] must be a pair of numbers") from exc
            if coord.shape != (2,):
                raise ValueError(f"pos[{node}] must be a pair of numbers")
            coords.append(coord)
        positions = np.asarray(coords, dtype=float)
        if not np.all(np.isfinite(positions)):
            raise ValueError("pos must contain finite coordinates")
        return positions

    if layout not in _LAYOUTS:
        raise ValueError(f"Unsupported layout {layout!r}; choose from {', '.join(_LAYOUTS)}")
    if layout_seed is not None:
        if isinstance(layout_seed, bool) or not isinstance(layout_seed, (int, np.integer)):
            raise TypeError("layout_seed must be an integer or None")

    if num_nodes == 1:
        return np.zeros((1, 2), dtype=float)

    import networkx as nx

    try:
        if layout == "spring":
            layout_pos = nx.spring_layout(nx_graph, seed=layout_seed)
        elif layout == "circular":
            layout_pos = nx.circular_layout(nx_graph)
        elif layout == "kamada_kawai":
            layout_pos = nx.kamada_kawai_layout(nx_graph)
        elif layout == "shell":
            layout_pos = nx.shell_layout(nx_graph)
        elif layout == "spectral":
            layout_pos = nx.spectral_layout(nx_graph)
        else:
            layout_pos = nx.random_layout(nx_graph, seed=layout_seed)
    except Exception as exc:
        raise ValueError(f"Failed to compute {layout!r} layout: {exc}") from exc

    positions = np.asarray([layout_pos[node] for node in range(num_nodes)], dtype=float)
    if not np.all(np.isfinite(positions)):
        raise ValueError(f"Layout {layout!r} produced non-finite coordinates")
    return positions


def _draw_network(
    graph: "IMGraph",
    nx_graph,
    coords: np.ndarray,
    *,
    node_colors: Sequence[Any],
    node_sizes: np.ndarray,
    labels: Sequence[int],
    edge_color: str,
    edge_width: float,
    edge_alpha: float,
    label_color: str,
    label_fontsize: float,
    title: Optional[str],
    ax: Optional["Axes"],
    figsize: Tuple[float, float],
    dpi: int,
    save_path: Optional[Union[str, Path]],
    show: bool,
    colorbar_mappable: Any = None,
    colorbar_label: Optional[str] = None,
    legend_handles: Any = None,
) -> Tuple["Figure", "Axes"]:
    """Draw nodes, edges, labels, and optional decorations on matplotlib axes."""
    plt, _, _, _ = _require_matplotlib()

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if not isinstance(edge_width, (int, float, np.integer, np.floating)) or isinstance(edge_width, bool):
        raise TypeError("edge_width must be a non-negative finite number")
    edge_width_value = float(edge_width)
    if not np.isfinite(edge_width_value) or edge_width_value < 0:
        raise ValueError("edge_width must be a non-negative finite number")

    if not isinstance(edge_alpha, (int, float, np.integer, np.floating)) or isinstance(edge_alpha, bool):
        raise TypeError("edge_alpha must be a number in [0, 1]")
    edge_alpha_value = float(edge_alpha)
    if not np.isfinite(edge_alpha_value) or not 0 <= edge_alpha_value <= 1:
        raise ValueError("edge_alpha must be in [0, 1]")

    if not isinstance(label_fontsize, (int, float, np.integer, np.floating)) or isinstance(label_fontsize, bool):
        raise TypeError("label_fontsize must be a positive finite number")
    label_fontsize_value = float(label_fontsize)
    if not np.isfinite(label_fontsize_value) or label_fontsize_value <= 0:
        raise ValueError("label_fontsize must be a positive finite number")

    pos = {node: (float(coords[node, 0]), float(coords[node, 1])) for node in range(graph.num_nodes)}
    if nx_graph.number_of_edges() > 0:
        import networkx as nx

        edge_kwargs = dict(
            ax=ax,
            edge_color=edge_color,
            width=edge_width_value,
            alpha=edge_alpha_value,
            nodelist=list(range(graph.num_nodes)),
        )
        if graph.directed:
            edge_kwargs.update(
                arrows=True,
                arrowstyle="-|>",
                arrowsize=8,
                connectionstyle="arc3,rad=0.05",
            )
        else:
            edge_kwargs.update(arrows=False)
        nx.draw_networkx_edges(nx_graph, pos, **edge_kwargs)

    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        s=node_sizes,
        c=list(node_colors),
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
    )

    for node in labels:
        x, y = coords[node]
        ax.annotate(
            str(node),
            (float(x), float(y)),
            ha="center",
            va="center",
            fontsize=label_fontsize_value,
            color=label_color,
            zorder=4,
        )

    if colorbar_mappable is not None:
        fig.colorbar(colorbar_mappable, ax=ax, fraction=0.046, pad=0.04, label=colorbar_label)

    if legend_handles:
        ax.legend(handles=legend_handles, loc="best", frameon=False)

    if title:
        ax.set_title(title)
    ax.set_aspect("equal")
    ax.margins(0.08)
    ax.axis("off")
    fig.tight_layout()

    if save_path is not None:
        path = Path(save_path)
        if path.parent != Path(""):
            path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()

    return fig, ax


def plot_graph(
    graph: "IMGraph",
    seeds: Optional[Iterable[int]] = None,
    *,
    node_values: Optional[Union[Sequence[float], Mapping[int, float]]] = None,
    pos: Optional[Mapping[int, Tuple[float, float]]] = None,
    layout: str = "spring",
    layout_seed: Optional[int] = 42,
    node_size: Union[float, Sequence[float]] = 80.0,
    node_color: Any = "#4c72b0",
    seed_color: str = "#d62728",
    seed_scale: float = 1.8,
    cmap: str = "viridis",
    edge_color: str = "#7f8c8d",
    edge_width: float = 0.8,
    edge_alpha: float = 0.4,
    labels: Union[bool, Iterable[int]] = False,
    label_color: str = "#222222",
    label_fontsize: float = 8.0,
    title: Optional[str] = None,
    colorbar: bool = True,
    colorbar_label: Optional[str] = None,
    ax: Optional["Axes"] = None,
    figsize: Tuple[float, float] = (8.0, 6.0),
    dpi: int = 150,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Tuple["Figure", "Axes"]:
    """Plot an IMGraph, optionally highlighting seed nodes and node values.

    Nodes can be colored by a scalar value (for example, activation frequency,
    degree, or centrality) using ``node_values``. Seed nodes are overlaid with
    ``seed_color`` and scaled by ``seed_scale``. The function returns the
    matplotlib figure and axes for further customization.

    Args:
        graph: Graph object to plot.
        seeds: Optional seed node IDs to highlight. Defaults to None.
        node_values: Optional per-node numeric values used for coloring. Accepts
            a sequence of length ``graph.num_nodes`` or a mapping from node IDs to
            values. Defaults to None.
        pos: Optional mapping from node IDs to ``(x, y)`` coordinates. If omitted,
            coordinates are computed with ``layout``. Defaults to None.
        layout: Layout name used when ``pos`` is None. Supports ``'spring'``,
            ``'circular'``, ``'kamada_kawai'``, ``'shell'``, ``'spectral'``, and
            ``'random'``. Defaults to ``'spring'``.
        layout_seed: Random seed for stochastic layouts. Defaults to 42.
        node_size: Scalar node size or a sequence of per-node sizes. Defaults to 80.0.
        node_color: Color for non-seed nodes when ``node_values`` is None. Defaults
            to ``'#4c72b0'``.
        seed_color: Color used for seed nodes. Defaults to ``'#d62728'``.
        seed_scale: Size multiplier applied to seed nodes. Defaults to 1.8.
        cmap: Matplotlib colormap name used for ``node_values``. Defaults to
            ``'viridis'``.
        edge_color: Edge color. Defaults to ``'#7f8c8d'``.
        edge_width: Edge line width. Defaults to 0.8.
        edge_alpha: Edge transparency in ``[0, 1]``. Defaults to 0.4.
        labels: Whether to show node labels. ``True`` shows all nodes, an iterable
            shows selected nodes, and ``False`` hides labels. Defaults to False.
        label_color: Node label color. Defaults to ``'#222222'``.
        label_fontsize: Node label font size. Defaults to 8.0.
        title: Optional axes title. Defaults to None.
        colorbar: Whether to show a colorbar for ``node_values``. Defaults to True.
        colorbar_label: Optional colorbar label. Defaults to ``'Node value'``.
        ax: Optional existing matplotlib axes to draw on. Defaults to None.
        figsize: Figure size in inches when creating a new figure. Defaults to
            ``(8.0, 6.0)``.
        dpi: Resolution used when saving the figure. Defaults to 150.
        save_path: Optional file path where the figure is saved. Defaults to None.
        show: Whether to call ``matplotlib.pyplot.show()``. Defaults to False.

    Returns:
        Tuple[Figure, Axes]: The matplotlib figure and axes containing the plot.

    Raises:
        ImportError: If matplotlib is not installed.
        TypeError: If any argument has an invalid type.
        ValueError: If the graph is empty or any argument value is invalid.

    Example:
        >>> from pynetim import IMGraph, plot_graph
        >>> g = IMGraph([(0, 1, 0.5), (1, 2, 0.5), (2, 0, 0.5)], directed=False)
        >>> fig, ax = plot_graph(g, seeds={0}, node_size=120, title='Seeds')
        >>> fig.savefig('graph.png')
    """
    _validate_graph(graph)
    num_nodes = graph.num_nodes
    seed_set = _validate_node_set(seeds, num_nodes, "seeds")
    sizes = _normalize_node_sizes(node_size, num_nodes, seed_set, seed_scale)

    plt, Normalize, ScalarMappable, _ = _require_matplotlib()
    label_nodes = _normalize_labels(labels, num_nodes)
    nx_graph = _build_networkx_graph(graph)
    coords = _get_positions(nx_graph, num_nodes, pos, layout, layout_seed)

    mappable = None
    if node_values is not None:
        values = _normalize_node_values(node_values, num_nodes)
        vmin = float(values.min())
        vmax = float(values.max())
        if vmin == vmax:
            vmin -= 0.5
            vmax += 0.5
        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap_obj = plt.get_cmap(cmap)
        colors = [cmap_obj(norm(value)) for value in values]
        if seed_set:
            for node in seed_set:
                colors[node] = seed_color
        if colorbar:
            mappable = ScalarMappable(norm=norm, cmap=cmap_obj)
            mappable.set_array(values)
    else:
        colors = [node_color] * num_nodes
        for node in seed_set:
            colors[node] = seed_color

    return _draw_network(
        graph,
        nx_graph,
        coords,
        node_colors=colors,
        node_sizes=sizes,
        labels=label_nodes,
        edge_color=edge_color,
        edge_width=edge_width,
        edge_alpha=edge_alpha,
        label_color=label_color,
        label_fontsize=label_fontsize,
        title=title,
        ax=ax,
        figsize=figsize,
        dpi=dpi,
        save_path=save_path,
        show=show,
        colorbar_mappable=mappable,
        colorbar_label=colorbar_label or "Node value",
    )


def plot_diffusion(
    graph: "IMGraph",
    seeds: Iterable[int],
    activated_nodes: Optional[Iterable[int]] = None,
    *,
    frequencies: Optional[Sequence[float]] = None,
    pos: Optional[Mapping[int, Tuple[float, float]]] = None,
    layout: str = "spring",
    layout_seed: Optional[int] = 42,
    node_size: Union[float, Sequence[float]] = 80.0,
    seed_color: str = "#d62728",
    activated_color: str = "#f28e2b",
    inactive_color: str = "#c7c7c7",
    seed_scale: float = 1.8,
    edge_color: str = "#7f8c8d",
    edge_width: float = 0.8,
    edge_alpha: float = 0.4,
    labels: Union[bool, Iterable[int]] = False,
    label_color: str = "#222222",
    label_fontsize: float = 8.0,
    legend: bool = True,
    title: Optional[str] = None,
    ax: Optional["Axes"] = None,
    figsize: Tuple[float, float] = (8.0, 6.0),
    dpi: int = 150,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Tuple["Figure", "Axes"]:
    """Plot seed, activated, and inactive nodes of a diffusion result.

    Seed nodes are drawn with ``seed_color``, activated non-seed nodes with
    ``activated_color``, and remaining nodes with ``inactive_color``. Optional
    per-node activation frequencies can be supplied to scale node sizes.

    Args:
        graph: Graph object to plot.
        seeds: Seed node IDs used in the diffusion.
        activated_nodes: Activated node IDs from a diffusion run. Nodes in both
            ``seeds`` and ``activated_nodes`` are treated as seeds. Defaults to None.
        frequencies: Optional per-node activation frequencies used to scale node
            sizes. Must contain non-negative finite values. Defaults to None.
        pos: Optional mapping from node IDs to ``(x, y)`` coordinates. Defaults to None.
        layout: Layout name used when ``pos`` is None. Defaults to ``'spring'``.
        layout_seed: Random seed for stochastic layouts. Defaults to 42.
        node_size: Scalar node size or a sequence of per-node sizes. Defaults to 80.0.
        seed_color: Color used for seed nodes. Defaults to ``'#d62728'``.
        activated_color: Color used for activated non-seed nodes. Defaults to
            ``'#f28e2b'``.
        inactive_color: Color used for inactive nodes. Defaults to ``'#c7c7c7'``.
        seed_scale: Size multiplier applied to seed nodes. Defaults to 1.8.
        edge_color: Edge color. Defaults to ``'#7f8c8d'``.
        edge_width: Edge line width. Defaults to 0.8.
        edge_alpha: Edge transparency in ``[0, 1]``. Defaults to 0.4.
        labels: Whether to show node labels. Defaults to False.
        label_color: Node label color. Defaults to ``'#222222'``.
        label_fontsize: Node label font size. Defaults to 8.0.
        legend: Whether to show a legend for the three node categories. Defaults
            to True.
        title: Optional axes title. Defaults to None.
        ax: Optional existing matplotlib axes to draw on. Defaults to None.
        figsize: Figure size in inches when creating a new figure. Defaults to
            ``(8.0, 6.0)``.
        dpi: Resolution used when saving the figure. Defaults to 150.
        save_path: Optional file path where the figure is saved. Defaults to None.
        show: Whether to call ``matplotlib.pyplot.show()``. Defaults to False.

    Returns:
        Tuple[Figure, Axes]: The matplotlib figure and axes containing the plot.

    Raises:
        ImportError: If matplotlib is not installed.
        TypeError: If any argument has an invalid type.
        ValueError: If the graph is empty or any argument value is invalid.

    Example:
        >>> from pynetim import IMGraph, IndependentCascadeModel, plot_diffusion
        >>> g = IMGraph([(0, 1, 0.5), (1, 2, 0.5), (2, 0, 0.5)], directed=False)
        >>> model = IndependentCascadeModel(g, {0}, record_activated=True)
        >>> model.run_single_simulation()
        >>> fig, ax = plot_diffusion(g, {0}, model.get_activated_nodes())
        >>> fig.savefig('diffusion.png')
    """
    _validate_graph(graph)
    num_nodes = graph.num_nodes
    seed_set = _validate_node_set(seeds, num_nodes, "seeds")
    activated_set = _validate_node_set(activated_nodes, num_nodes, "activated_nodes")
    sizes = _normalize_node_sizes(node_size, num_nodes, seed_set, seed_scale)
    frequency_values = _normalize_frequencies(frequencies, num_nodes)

    if frequency_values is not None:
        max_frequency = float(frequency_values.max())
        if max_frequency > 0:
            sizes = sizes * (1.0 + 1.5 * (frequency_values / max_frequency))

    colors = [inactive_color] * num_nodes
    for node in activated_set:
        colors[node] = activated_color
    for node in seed_set:
        colors[node] = seed_color

    label_nodes = _normalize_labels(labels, num_nodes)
    nx_graph = _build_networkx_graph(graph)
    coords = _get_positions(nx_graph, num_nodes, pos, layout, layout_seed)

    _, _, _, Line2D = _require_matplotlib()
    legend_handles = None
    if legend:
        legend_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                label="Seeds",
                markerfacecolor=seed_color,
                markeredgecolor="none",
                markersize=8,
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                label="Activated",
                markerfacecolor=activated_color,
                markeredgecolor="none",
                markersize=8,
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                label="Inactive",
                markerfacecolor=inactive_color,
                markeredgecolor="none",
                markersize=8,
            ),
        ]

    return _draw_network(
        graph,
        nx_graph,
        coords,
        node_colors=colors,
        node_sizes=sizes,
        labels=label_nodes,
        edge_color=edge_color,
        edge_width=edge_width,
        edge_alpha=edge_alpha,
        label_color=label_color,
        label_fontsize=label_fontsize,
        title=title,
        ax=ax,
        figsize=figsize,
        dpi=dpi,
        save_path=save_path,
        show=show,
        legend_handles=legend_handles,
    )
