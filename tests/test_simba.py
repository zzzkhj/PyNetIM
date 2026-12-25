import sys

import pytest

from pynetim import IMGraph
from pynetim.algorithms import SIMBAAlgorithm


def _small_graph():
    return IMGraph(
        [(0, 1, 0.6), (1, 2, 0.6), (2, 0, 0.6), (0, 3, 0.5), (3, 4, 0.5)],
        directed=True,
        num_nodes=5,
    )


def _fast_kwargs(**overrides):
    kwargs = dict(
        diffusion_model='IC',
        num_samples=6,
        mc_rounds=2,
        epochs=4,
        batch_size=4,
        search_iterations=4,
        search_batch_size=2,
        device='cpu',
        random_seed=7,
    )
    kwargs.update(overrides)
    return kwargs


def test_simba_available_and_runs_without_ndlib():
    assert SIMBAAlgorithm is not None
    graph = _small_graph()
    algo = SIMBAAlgorithm(graph, **_fast_kwargs())
    seeds = algo.run(k=2)
    assert len(seeds) == 2
    assert seeds <= set(range(graph.num_nodes))
    assert set(algo.seeds) == seeds
    assert 'ndlib' not in sys.modules


def test_simba_lt_and_deterministic():
    graph = _small_graph()
    algo1 = SIMBAAlgorithm(graph, **_fast_kwargs(diffusion_model='LT'))
    algo2 = SIMBAAlgorithm(graph, **_fast_kwargs(diffusion_model='LT'))
    assert algo1.run(k=2) == algo2.run(k=2)


def test_simba_edge_cases():
    empty_graph = IMGraph([], directed=True, num_nodes=0)
    algo = SIMBAAlgorithm(empty_graph, **_fast_kwargs(num_samples=2, epochs=1))
    assert algo.run(k=2) == set()

    graph = _small_graph()
    algo = SIMBAAlgorithm(graph, **_fast_kwargs(num_samples=2, epochs=1))
    assert algo.run(k=0) == set()
    assert algo.run(k=graph.num_nodes) == set(range(graph.num_nodes))

    with pytest.raises(ValueError):
        SIMBAAlgorithm(graph, **_fast_kwargs(diffusion_model='SIS'))
    with pytest.raises(FileNotFoundError):
        SIMBAAlgorithm(graph, pretrained=True, device='cpu')


def test_simba_save_load_and_allowed_nodes(tmp_path):
    graph = _small_graph()
    path = tmp_path / "simba.pt"
    algo = SIMBAAlgorithm(graph, **_fast_kwargs())
    expected = algo.run(k=2)
    algo.save(str(path))

    loaded = SIMBAAlgorithm(graph, weights_path=str(path), device='cpu', random_seed=7)
    assert loaded.run(k=2) == expected

    restricted = SIMBAAlgorithm(
        graph,
        allowed_nodes=[0, 1, 2],
        **_fast_kwargs(),
    )
    restricted_seeds = restricted.run(k=2)
    assert restricted_seeds <= {0, 1, 2}

    with pytest.raises(ValueError):
        SIMBAAlgorithm(
            graph,
            allowed_nodes=[0, 1],
            **_fast_kwargs(),
        ).run(k=3)

    with pytest.raises(ValueError):
        SIMBAAlgorithm(graph, allowed_nodes=[0, 99], **_fast_kwargs())

    bad_state = {"foo": 1}
    import torch

    bad_path = tmp_path / "bad.pt"
    torch.save(bad_state, bad_path)
    with pytest.raises(ValueError):
        SIMBAAlgorithm(graph, weights_path=str(bad_path), device='cpu')
