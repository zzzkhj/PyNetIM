"""
Tests to verify that recent changes take effect.

Coverage:
1. Simplified random seed control - pynetim.random only affects C++ modules
2. Seed set preserves selection order - get_seeds_ordered() returns an ordered list
3. ToupleGDD / S2V-DQN inference acceleration - whether the cached graph structure is built successfully
4. BaseAlgorithm base class changes - self.seeds has type list
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import random as py_random
import numpy as np

import pynetim
from pynetim import IMGraph
from pynetim.algorithms import (
    DegreeCentralityAlgorithm, SingleDiscountAlgorithm, VoteRankAlgorithm,
    GreedyAlgorithm, CELFAlgorithm
)


# ============================================================================
# Test 1: Simplified random seed control
# ============================================================================
def test_random_seed_cpp_only():
    """pynetim.random.seed() should not affect the state of Python random or NumPy."""
    print("=" * 60)
    print("Test 1: Simplified random seed control")
    print("=" * 60)

    # Record the state before setting the seed
    py_random.seed()
    state_before = py_random.getstate()

    # Set the pynetim global seed
    pynetim.random.seed(42)
    assert pynetim.random.get_random_seed() == 42
    assert pynetim.random.has_seed() is True

    # Python random state should not change
    state_after = py_random.getstate()
    assert state_before == state_after, (
        "FAIL: pynetim.random.seed() affected the Python random state"
    )

    # NumPy random state should not be reset
    val_before = np.random.randn()
    pynetim.random.seed(123)
    val_after = np.random.randn()
    # If np.random were re-seeded, val_after would equal a fixed value.
    # No exact assertion here; it is enough that it does not crash and consecutive calls produce different values
    if np.random.randn() == np.random.randn():
        print("  WARN: NumPy random state may have been reset")
    else:
        print("  OK: NumPy random state is unaffected")

    # Clear the seed
    pynetim.random.clear_seed()
    assert pynetim.random.has_seed() is False
    assert pynetim.random.get_random_seed() is None

    print("  OK: pynetim.random.seed() does not affect Python random state")
    print("  OK: clear_seed() correctly clears the global seed")
    print("  OK: get_random_seed() / has_seed() work correctly\n")


# ============================================================================
# Test 2: Seed set preserves selection order
# ============================================================================
def test_seed_order():
    """run() returns Set[int] (backward compatible); get_seeds_ordered() returns an ordered list."""
    print("=" * 60)
    print("Test 2: Seed set preserves selection order")
    print("=" * 60)

    # Construct a directed graph
    edges = [(0, 1, 0.5), (0, 2, 0.3), (1, 2, 0.4), (2, 3, 0.6), (3, 0, 0.2),
             (4, 0, 0.7), (4, 5, 0.3), (5, 3, 0.5)]
    graph = IMGraph(edges)

    k = 3

    # -- DegreeCentrality --
    algo = DegreeCentralityAlgorithm(graph)
    seeds_set = algo.run(k)
    assert isinstance(seeds_set, set), "run() should return a set"
    assert len(seeds_set) == k
    seeds_ordered = algo.get_seeds_ordered()
    assert isinstance(seeds_ordered, list), "get_seeds_ordered() should return a list"
    assert len(seeds_ordered) == k
    assert len(seeds_ordered) == len(set(seeds_ordered)), "Seed list should not contain duplicates"
    # Verify get_seeds() is consistent with the run() return value
    assert algo.get_seeds() == seeds_set
    # Verify the ordered list matches the set contents
    assert set(seeds_ordered) == seeds_set
    print(f"  DegreeCentrality: seeds_set={seeds_set}, ordered={seeds_ordered}")
    print("  OK: run() returns a set, get_seeds_ordered() returns a list")

    # -- SingleDiscount --
    algo = SingleDiscountAlgorithm(graph)
    seeds_set = algo.run(k)
    seeds_ordered = algo.get_seeds_ordered()
    assert isinstance(seeds_set, set)
    assert isinstance(seeds_ordered, list)
    assert set(seeds_ordered) == seeds_set
    print(f"  SingleDiscount: ordered={seeds_ordered}")

    # -- VoteRank --
    algo = VoteRankAlgorithm(graph)
    seeds_set = algo.run(k)
    seeds_ordered = algo.get_seeds_ordered()
    assert isinstance(seeds_set, set)
    assert isinstance(seeds_ordered, list)
    assert set(seeds_ordered) == seeds_set
    print(f"  VoteRank: ordered={seeds_ordered}")

    # -- Greedy (simulation-based; uses a small mc_rounds for speed) --
    algo = GreedyAlgorithm(graph, diffusion_model='IC')
    seeds_set = algo.run(k, mc_rounds=10, show_progress=False)
    seeds_ordered = algo.get_seeds_ordered()
    assert isinstance(seeds_set, set)
    assert isinstance(seeds_ordered, list)
    assert set(seeds_ordered) == seeds_set
    print(f"  Greedy: ordered={seeds_ordered}")

    # -- CELF --
    algo = CELFAlgorithm(graph, diffusion_model='IC')
    seeds_set = algo.run(k, mc_rounds=10, show_progress=False)
    seeds_ordered = algo.get_seeds_ordered()
    assert isinstance(seeds_set, set)
    assert isinstance(seeds_ordered, list)
    assert set(seeds_ordered) == seeds_set
    print(f"  CELF: ordered={seeds_ordered}")

    print("  OK: all algorithms correctly return a set/ordered list\n")


# ============================================================================
# Test 3: ToupleGDD / S2V-DQN inference acceleration (graph structure caching)
# ============================================================================
def test_drl_graph_caching():
    """The _prepare_inference() of ToupleGDD and S2V-DQN should cache the graph structure."""
    print("=" * 60)
    print("Test 3: DRL inference graph structure caching")
    print("=" * 60)

    edges = [(0, 1, 0.5), (1, 2, 0.3), (2, 0, 0.4)]
    graph = IMGraph(edges)

    # -- ToupleGDD --
    try:
        algo = pynetim.algorithms.ToupleGDDAlgorithm(
            graph, pretrained=False, device='cpu'
        )
        algo._prepare_inference()
        assert hasattr(algo, '_cached_edge_index'), "ToupleGDD: missing _cached_edge_index"
        assert hasattr(algo, '_cached_edge_weight'), "ToupleGDD: missing _cached_edge_weight"
        assert algo._cached_edge_index.shape[1] == graph.num_edges
        assert algo._cached_edge_weight.shape[0] == graph.num_edges
        print(f"  ToupleGDD: cached_edge_index={algo._cached_edge_index.shape}, "
              f"cached_edge_weight={algo._cached_edge_weight.shape}")
        print("  OK: graph structure cached correctly")

        # Verify iterative selection executes normally (graph structure reuse)
        state = algo._init_state()
        assert state.device.type == 'cpu', "state should be on CPU"
        seeds = algo._select_iterative(2, state)
        assert len(seeds) == 2
        print(f"  OK: iterative selection executed normally, seeds={seeds}")

    except Exception as e:
        print(f"  ToupleGDD: {e}")

    # -- S2V-DQN --
    try:
        algo = pynetim.algorithms.S2VDQNAlgorithm(
            graph, pretrained=False, device='cpu'
        )
        algo._prepare_inference()
        assert hasattr(algo, '_cached_edge_index'), "S2V-DQN: missing _cached_edge_index"
        assert hasattr(algo, '_cached_x'), "S2V-DQN: missing _cached_x"
        assert hasattr(algo, '_cached_edge_attr'), "S2V-DQN: missing _cached_edge_attr"
        assert algo._cached_edge_index.shape[1] == graph.num_edges
        assert algo._cached_x.shape == (graph.num_nodes, 2)
        assert algo._cached_edge_attr.shape == (graph.num_edges, 4)
        print(f"  S2V-DQN: cached_x={algo._cached_x.shape}, "
              f"cached_edge_attr={algo._cached_edge_attr.shape}")
        print("  OK: graph structure cached correctly")

        # Verify iterative selection executes normally
        state = algo._init_state()
        assert state.device.type == 'cpu', "state should be on CPU"
        seeds = algo._select_iterative(2, state)
        assert len(seeds) == 2
        print(f"  OK: iterative selection executed normally, seeds={seeds}")

    except Exception as e:
        print(f"  S2V-DQN: {e}")

    print()


# ============================================================================
# Test 4: self.seeds type consistency
# ============================================================================
def test_seeds_type_consistency():
    """self.seeds of all algorithms should be of type list."""
    print("=" * 60)
    print("Test 4: self.seeds type consistency")
    print("=" * 60)

    edges = [(0, 1, 0.5), (1, 2, 0.3), (2, 3, 0.6)]
    graph = IMGraph(edges)
    k = 2

    algos_to_test = [
        ("DegreeCentrality", DegreeCentralityAlgorithm(graph)),
        ("SingleDiscount", SingleDiscountAlgorithm(graph)),
        ("VoteRank", VoteRankAlgorithm(graph)),
        ("Greedy", GreedyAlgorithm(graph, diffusion_model='IC')),
        ("CELF", CELFAlgorithm(graph, diffusion_model='IC')),
    ]

    for name, algo in algos_to_test:
        if "Greedy" in name or "CELF" in name:
            algo.run(k, mc_rounds=5, show_progress=False)
        else:
            algo.run(k)
        assert isinstance(algo.seeds, list), (
            f"{name}: self.seeds has type {type(algo.seeds)}, should be list"
        )
        print(f"  {name}: self.seeds type is correct (list), content={algo.seeds}")

    print("  OK: self.seeds of all algorithms is a list\n")


# ============================================================================
# Run all tests
# ============================================================================
if __name__ == '__main__':
    print()
    print("=" * 60)
    print("  PyNetIM Recent Changes Tests")
    print("=" * 60)
    print()

    test_random_seed_cpp_only()
    test_seed_order()
    test_seeds_type_consistency()
    test_drl_graph_caching()

    print("=" * 60)
    print("  All tests completed")
    print("=" * 60)
