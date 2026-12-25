import sys

import numpy as np
import pytest
import torch

from pynetim import IMGraph
from pynetim.algorithms import HyRESAlgorithm


def _small_graph(directed=False):
    return IMGraph(
        [(0, 1, 0.6), (1, 2, 0.6), (2, 0, 0.6), (0, 3, 0.5), (3, 4, 0.5)],
        directed=directed,
        num_nodes=5,
    )


def _fast_kwargs(**overrides):
    kwargs = dict(
        gnn_variant='GAT',
        hidden_dim=8,
        num_layers=1,
        epochs=3,
        learning_rate=1e-3,
        patience=10,
        device='cpu',
        random_seed=11,
    )
    kwargs.update(overrides)
    return kwargs


def test_hyres_available_and_runs_without_ndlib():
    assert HyRESAlgorithm is not None
    graph = _small_graph()
    algo = HyRESAlgorithm(graph, **_fast_kwargs())
    seeds = algo.run(k=2)
    assert len(seeds) == 2
    assert seeds <= set(range(graph.num_nodes))
    assert set(algo.seeds) == seeds
    assert 'ndlib' not in sys.modules


def test_hyres_deterministic_and_modes():
    graph = _small_graph()
    algo1 = HyRESAlgorithm(graph, **_fast_kwargs(inference_mode='full'))
    algo2 = HyRESAlgorithm(graph, **_fast_kwargs(inference_mode='full'))
    assert algo1.run(k=2) == algo2.run(k=2)

    fast = HyRESAlgorithm(graph, **_fast_kwargs(inference_mode='fast', gnn_variant='GCN'))
    seeds_fast = fast.run(k=2)
    assert len(seeds_fast) == 2
    assert seeds_fast <= set(range(graph.num_nodes))


def test_hyres_directed_graph_and_custom_features():
    graph = _small_graph(directed=True)
    features = np.arange(graph.num_nodes * 3, dtype=np.float32).reshape(graph.num_nodes, 3)
    algo = HyRESAlgorithm(graph, node_features=features, **_fast_kwargs())
    seeds = algo.run(k=2)
    assert len(seeds) == 2
    assert seeds <= set(range(graph.num_nodes))


def test_hyres_edge_cases_and_validation():
    empty_graph = IMGraph([], directed=True, num_nodes=0)
    algo = HyRESAlgorithm(empty_graph, **_fast_kwargs(epochs=1))
    assert algo.run(k=2) == set()

    graph = _small_graph()
    algo = HyRESAlgorithm(graph, **_fast_kwargs(epochs=1))
    assert algo.run(k=0) == set()
    assert algo.run(k=graph.num_nodes) == set(range(graph.num_nodes))

    with pytest.raises(ValueError):
        HyRESAlgorithm(graph, **_fast_kwargs(gnn_variant='UNKNOWN'))
    with pytest.raises(ValueError):
        HyRESAlgorithm(graph, **_fast_kwargs(hidden_dim=7))
    with pytest.raises(ValueError):
        HyRESAlgorithm(graph, **_fast_kwargs(inference_mode='invalid'))
    with pytest.raises(ValueError):
        HyRESAlgorithm(graph, node_features=np.zeros((2, 3)), **_fast_kwargs())
    with pytest.raises(FileNotFoundError):
        HyRESAlgorithm(graph, pretrained=True, device='cpu')


def test_hyres_save_load_allowed_nodes_and_weights(tmp_path):
    graph = _small_graph()
    path = tmp_path / "hyres.pt"
    algo = HyRESAlgorithm(graph, **_fast_kwargs())
    expected = algo.run(k=2)
    algo.save(str(path))

    loaded = HyRESAlgorithm(graph, weights_path=str(path), device='cpu', random_seed=11)
    assert loaded.run(k=2) == expected

    restricted = HyRESAlgorithm(graph, allowed_nodes=[0, 1, 2], **_fast_kwargs())
    restricted_seeds = restricted.run(k=2)
    assert restricted_seeds <= {0, 1, 2}

    with pytest.raises(ValueError):
        HyRESAlgorithm(graph, allowed_nodes=[0, 1], **_fast_kwargs()).run(k=3)
    with pytest.raises(ValueError):
        HyRESAlgorithm(graph, allowed_nodes=[0, 99], **_fast_kwargs())

    bad_path = tmp_path / "bad.pt"
    torch.save({"foo": 1}, bad_path)
    with pytest.raises(ValueError):
        HyRESAlgorithm(graph, weights_path=str(bad_path), device='cpu')
