import sys

import pytest
import torch

from pynetim import IMGraph
from pynetim.algorithms import HIMAlgorithm


def _small_graph(directed=True):
    return IMGraph(
        [(0, 1, 0.6), (1, 2, 0.6), (2, 0, 0.6), (0, 3, 0.5), (3, 4, 0.5)],
        directed=directed,
        num_nodes=5,
    )


def _fast_kwargs(**overrides):
    kwargs = dict(
        diffusion_model='IC',
        dim=4,
        num_negs=2,
        epochs=3,
        batch_size=4,
        num_instances=2,
        selection_method='ASW',
        window_size=2,
        device='cpu',
        random_seed=7,
    )
    kwargs.update(overrides)
    return kwargs


def test_him_available_and_runs_without_ndlib():
    assert HIMAlgorithm is not None
    graph = _small_graph()
    algo = HIMAlgorithm(graph, **_fast_kwargs())
    seeds = algo.run(k=2)
    assert len(seeds) == 2
    assert seeds <= set(range(graph.num_nodes))
    assert set(algo.seeds) == seeds
    assert 'ndlib' not in sys.modules


def test_him_ic_lt_deterministic_and_selection_methods():
    graph = _small_graph()
    algo1 = HIMAlgorithm(graph, **_fast_kwargs(diffusion_model='IC'))
    algo2 = HIMAlgorithm(graph, **_fast_kwargs(diffusion_model='IC'))
    assert algo1.run(k=2) == algo2.run(k=2)

    algo_lt = HIMAlgorithm(graph, **_fast_kwargs(diffusion_model='LT', selection_method='HBO'))
    seeds_lt = algo_lt.run(k=2)
    assert len(seeds_lt) == 2
    assert seeds_lt <= set(range(graph.num_nodes))


def test_him_undirected_graph_and_default_seed():
    graph = _small_graph(directed=False)
    algo = HIMAlgorithm(graph, **_fast_kwargs(random_seed=None, num_instances=1, epochs=1))
    seeds = algo.run(k=2)
    assert len(seeds) == 2
    assert seeds <= set(range(graph.num_nodes))


def test_him_edge_cases_and_validation():
    empty_graph = IMGraph([], directed=True, num_nodes=0)
    algo = HIMAlgorithm(empty_graph, **_fast_kwargs(num_instances=1, epochs=1))
    assert algo.run(k=2) == set()

    graph = _small_graph()
    algo = HIMAlgorithm(graph, **_fast_kwargs(num_instances=1, epochs=1))
    assert algo.run(k=0) == set()
    assert algo.run(k=graph.num_nodes) == set(range(graph.num_nodes))

    with pytest.raises(ValueError):
        HIMAlgorithm(graph, **_fast_kwargs(diffusion_model='SIS'))
    with pytest.raises(ValueError):
        HIMAlgorithm(graph, **_fast_kwargs(dim=3))
    with pytest.raises(ValueError):
        HIMAlgorithm(graph, **_fast_kwargs(selection_method='UNKNOWN'))
    with pytest.raises(ValueError):
        HIMAlgorithm(graph, **_fast_kwargs(seed_sample_mode='unknown'))
    with pytest.raises(FileNotFoundError):
        HIMAlgorithm(graph, pretrained=True, device='cpu')


def test_him_save_load_and_allowed_nodes(tmp_path):
    graph = _small_graph()
    path = tmp_path / "him.pt"
    algo = HIMAlgorithm(graph, **_fast_kwargs())
    expected = algo.run(k=2)
    algo.save(str(path))

    loaded = HIMAlgorithm(graph, weights_path=str(path), device='cpu', random_seed=7)
    assert loaded.run(k=2) == expected

    restricted = HIMAlgorithm(
        graph,
        allowed_nodes=[0, 1, 2],
        **_fast_kwargs(),
    )
    restricted_seeds = restricted.run(k=2)
    assert restricted_seeds <= {0, 1, 2}

    with pytest.raises(ValueError):
        HIMAlgorithm(
            graph,
            allowed_nodes=[0, 1],
            **_fast_kwargs(),
        ).run(k=3)

    with pytest.raises(ValueError):
        HIMAlgorithm(graph, allowed_nodes=[0, 99], **_fast_kwargs())

    bad_path = tmp_path / "bad.pt"
    torch.save({"foo": 1}, bad_path)
    with pytest.raises(ValueError):
        HIMAlgorithm(graph, weights_path=str(bad_path), device='cpu')
