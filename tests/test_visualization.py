"""Tests for matplotlib-based graph and diffusion visualization."""

import pytest
import numpy as np

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from pynetim import IMGraph, plot_diffusion, plot_graph


def _graph(directed=False, num_nodes=5):
    edges = [(0, 1, 0.6), (1, 2, 0.6), (2, 0, 0.6), (0, 3, 0.5), (3, 4, 0.5)]
    return IMGraph(edges, directed=directed, num_nodes=num_nodes)


def test_plot_graph_basic_save_and_existing_axes(tmp_path):
    g = _graph()
    out = tmp_path / "nested" / "graph.png"
    fig, ax = plot_graph(
        g,
        seeds={0, 2},
        labels=True,
        title="Seed graph",
        save_path=out,
        figsize=(5, 4),
    )
    try:
        assert out.exists() and out.stat().st_size > 0
        assert ax.get_title() == "Seed graph"
        assert not ax.axison
        assert len(ax.collections) >= 1
    finally:
        plt.close(fig)

    fig, existing_ax = plt.subplots()
    try:
        returned_fig, returned_ax = plot_graph(g, seeds={0}, ax=existing_ax)
        assert returned_fig is fig
        assert returned_ax is existing_ax
    finally:
        plt.close(fig)


def test_plot_graph_node_values_and_layout_positions():
    g = _graph()
    values = {node: float(node) for node in range(g.num_nodes)}
    fig, ax = plot_graph(
        g,
        seeds={0},
        node_values=values,
        colorbar=True,
        colorbar_label="Activation",
        cmap="plasma",
    )
    try:
        assert len(fig.axes) == 2
    finally:
        plt.close(fig)

    fig, _ = plot_graph(g, node_values=[1.0] * g.num_nodes)
    try:
        assert len(fig.axes) == 2
    finally:
        plt.close(fig)

    pos = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (2.0, 0.0), 3: (3.0, 0.0), 4: (4.0, 0.0)}
    fig_a, ax_a = plot_graph(g, pos=pos)
    fig_b, ax_b = plot_graph(g, pos=pos)
    try:
        offsets_a = ax_a.collections[-1].get_offsets()
        offsets_b = ax_b.collections[-1].get_offsets()
        np.testing.assert_allclose(offsets_a, offsets_b)
        np.testing.assert_allclose(offsets_a[:, 0], [0, 1, 2, 3, 4])
    finally:
        plt.close(fig_a)
        plt.close(fig_b)

    fig_c, ax_c = plot_graph(g, layout="circular", layout_seed=7)
    fig_d, ax_d = plot_graph(g, layout="circular", layout_seed=7)
    try:
        np.testing.assert_allclose(
            ax_c.collections[-1].get_offsets(),
            ax_d.collections[-1].get_offsets(),
        )
    finally:
        plt.close(fig_c)
        plt.close(fig_d)


def test_plot_graph_directed_and_isolated_nodes(tmp_path):
    directed = _graph(directed=True, num_nodes=6)
    out = tmp_path / "directed.png"
    fig, ax = plot_graph(directed, seeds={0}, labels={0, 1}, title="Directed", save_path=out)
    try:
        assert out.exists() and out.stat().st_size > 0
        assert ax.get_title() == "Directed"
    finally:
        plt.close(fig)

    isolated = IMGraph([], num_nodes=3)
    fig, ax = plot_graph(isolated, seeds={1}, labels=True)
    try:
        assert len(ax.collections) == 1
    finally:
        plt.close(fig)

    single = IMGraph([], num_nodes=1)
    fig, _ = plot_graph(single, seeds={0})
    plt.close(fig)


def test_plot_diffusion_categories_frequencies_and_legend(tmp_path):
    g = _graph()
    activated = {0, 1, 3}
    frequencies = [4, 2, 0, 1, 0]
    out = tmp_path / "diffusion.png"
    fig, ax = plot_diffusion(
        g,
        seeds={0},
        activated_nodes=activated,
        frequencies=frequencies,
        labels=True,
        title="Diffusion",
        save_path=out,
    )
    try:
        assert out.exists() and out.stat().st_size > 0
        assert ax.get_title() == "Diffusion"
        legend = ax.get_legend()
        assert legend is not None
        assert [text.get_text() for text in legend.get_texts()] == [
            "Seeds",
            "Activated",
            "Inactive",
        ]
    finally:
        plt.close(fig)

    fig, ax = plot_diffusion(g, seeds=set(), activated_nodes=None, legend=False)
    try:
        assert ax.get_legend() is None
    finally:
        plt.close(fig)


def test_visualization_validation():
    g = _graph()
    empty = IMGraph([], num_nodes=0)

    with pytest.raises(ValueError):
        plot_graph(empty)
    with pytest.raises(ValueError):
        plot_diffusion(empty, seeds=set())

    with pytest.raises(TypeError):
        plot_graph("not a graph")
    with pytest.raises(TypeError):
        plot_graph(g, seeds={1.5})
    with pytest.raises(ValueError):
        plot_graph(g, seeds={g.num_nodes})
    with pytest.raises(TypeError):
        plot_graph(g, seeds="0")

    with pytest.raises(ValueError):
        plot_graph(g, node_values=[1.0, 2.0])
    with pytest.raises(ValueError):
        plot_graph(g, node_values={0: 1.0})
    with pytest.raises(ValueError):
        plot_graph(g, node_values=[1.0, np.nan, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        plot_graph(g, node_size=[10.0, 20.0])
    with pytest.raises(ValueError):
        plot_graph(g, node_size=0.0)
    with pytest.raises(ValueError):
        plot_graph(g, layout="unknown")

    with pytest.raises(ValueError):
        plot_graph(g, pos={node: (0.0, 0.0) for node in range(g.num_nodes - 1)})
    with pytest.raises(ValueError):
        plot_graph(g, labels={g.num_nodes})

    with pytest.raises(ValueError):
        plot_diffusion(g, seeds={0}, frequencies=[1.0, 2.0])
    with pytest.raises(ValueError):
        plot_diffusion(g, seeds={0}, frequencies=[1.0, -1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        plot_graph(g, edge_alpha=1.5)
    with pytest.raises(ValueError):
        plot_graph(g, seed_scale=0.0)
