"""Phase 1 regression tests: C++ graph structure, diffusion models, and core RIS fixes."""

import pytest

import pynetim
from pynetim import IMGraph
from pynetim.diffusion_model import (
    IndependentCascadeModel,
    LinearThresholdModel,
    SusceptibleInfectedModel,
    SusceptibleInfectedRecoveredModel,
    BaseMultiprocessDiffusionModel,
)
from pynetim.algorithms.ris import (
    BaseRISAlgorithm,
    IMMAlgorithm,
    TIMAlgorithm,
    TIMPlusAlgorithm,
    OPIMAlgorithm,
    OPIMCAlgorithm,
)


# ---------------------------------------------------------------------------
# Graph.h
# ---------------------------------------------------------------------------

def test_undirected_in_neighbors_and_weight_update():
    g = IMGraph([(0, 1), (1, 2)], directed=False)
    assert sorted(g.in_neighbors(1)) == [0, 2]
    assert sorted(g.in_neighbors(0)) == [1]
    assert g.in_degree(1) == 2 and g.out_degree(1) == 2

    g.update_edge_weight(0, 1, 0.25)
    assert g.get_edge_weight(0, 1) == pytest.approx(0.25)
    assert g.get_edge_weight(1, 0) == pytest.approx(0.25)
    weights_1 = dict(g.out_neighbors_with_weights(1))
    assert weights_1[0] == pytest.approx(0.25)

    g.add_edge(1, 0, 0.75)  # Duplicate addition should update weights in both directions
    assert g.get_edge_weight(0, 1) == pytest.approx(0.75)
    assert g.get_edge_weight(1, 0) == pytest.approx(0.75)

    g.remove_edge(0, 1)
    assert not g.has_edge(0, 1)
    assert not g.has_edge(1, 0)
    assert g.num_edges == 1
    assert g.in_neighbors(1) == [2]


def test_isolated_nodes_and_edge_input_validation():
    empty = IMGraph([], num_nodes=5)
    assert empty.num_nodes == 5
    assert empty.num_edges == 0
    assert empty.get_all_degrees() == [0, 0, 0, 0, 0]

    g = IMGraph([(0, 1, 0.4), (1, 2, 0.8)], directed=True)
    assert g.get_edge_weight(0, 1) == pytest.approx(0.4)
    assert g.get_edge_weight(1, 2) == pytest.approx(0.8)

    with pytest.raises(ValueError):
        IMGraph([(0, 1)], weights=[0.1, 0.2])

    with pytest.raises(ValueError):
        IMGraph([(0, 1)], num_nodes=1, renumber=False)

    with pytest.raises(IndexError):
        g.out_neighbors(99)
    with pytest.raises(IndexError):
        g.in_neighbors(-1)


def test_graph_conversions_preserve_isolated_nodes_and_weight_attr():
    nx = pytest.importorskip("networkx")
    nx_g = nx.DiGraph()
    nx_g.add_nodes_from([0, 1, 2, 3])
    nx_g.add_edge(0, 1, cost=0.3)
    g = pynetim.from_networkx(nx_g, weight_attr="cost", default_weight=0.9)
    assert g.num_nodes == 4
    assert g.get_edge_weight(0, 1) == pytest.approx(0.3)

    ig = pytest.importorskip("igraph")
    ig_g = ig.Graph(n=4, edges=[(0, 1), (1, 2)], directed=True)
    ig_g.es["cost"] = [0.2, 0.6]
    g2 = pynetim.from_igraph(ig_g, weight_attr="cost", default_weight=0.9)
    assert g2.num_nodes == 4
    assert g2.get_edge_weight(0, 1) == pytest.approx(0.2)
    assert g2.get_edge_weight(1, 2) == pytest.approx(0.6)

    sp = pytest.importorskip("scipy.sparse")
    mat = sp.csr_matrix([[0, 0.5, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    g3 = pynetim.from_scipy_sparse(mat)
    assert g3.num_nodes == 4
    assert g3.get_edge_weight(0, 1) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Diffusion models
# ---------------------------------------------------------------------------

def test_sir_spreads_before_recovery():
    g = IMGraph([(0, 1)], directed=True)
    sir = SusceptibleInfectedRecoveredModel(g, {0}, beta=1.0, gamma=1.0)
    assert sir.run_single_simulation(random_seed=1) == 2

    chain = IMGraph([(0, 1), (1, 2)], directed=True)
    sir_chain = SusceptibleInfectedRecoveredModel(chain, {0}, beta=1.0, gamma=1.0)
    assert sir_chain.run_single_simulation(random_seed=1) == 3


def test_si_respects_max_steps():
    chain = IMGraph([(0, 1), (1, 2)], directed=True)
    si = SusceptibleInfectedModel(chain, {0}, beta=1.0, max_steps=1)
    assert si.run_single_simulation(random_seed=1) == 2
    si.set_max_steps(2)
    assert si.run_single_simulation(random_seed=1) == 3
    si.set_max_steps(0)
    assert si.run_single_simulation(random_seed=1) == 3

    with pytest.raises(ValueError):
        SusceptibleInfectedModel(chain, {0}, beta=1.0, max_steps=-1)
    with pytest.raises(ValueError):
        si.set_max_steps(-1)


def test_si_infected_nodes_retry_each_step_and_unlimited_stops_at_reachable():
    # Node 2 is isolated and unreachable; with unlimited steps, SI should stop after all reachable nodes in {0,1} are infected, and node 0 retries at every step
    g = IMGraph([(0, 1)], directed=True, num_nodes=3)
    si = SusceptibleInfectedModel(g, {0}, beta=0.5, max_steps=0)
    for seed in range(20):
        assert si.run_single_simulation(random_seed=seed) == 2


def test_lt_thresholds_fixed_and_influence_accumulates_within_a_trial():
    # Node 2 needs to accumulate 0->2(0.5) + 1->2(0.5) across two propagation steps to reach the threshold 0.9
    g = IMGraph([(0, 1, 0.9), (0, 2, 0.5), (1, 2, 0.5)], directed=True)
    lt = LinearThresholdModel(g, {0}, theta_l=0.9, theta_h=0.9)
    assert lt.run_single_simulation(random_seed=1) == 3


def test_record_activated_resets_and_both_modes_work():
    g = IMGraph([(0, 1), (2, 3)], weights=1.0, directed=True)
    ic = IndependentCascadeModel(
        g, {0}, record_activated=True, record_activation_frequency=True
    )
    assert ic.run_single_simulation(random_seed=1) == 2
    assert ic.get_activated_nodes() == {0, 1}
    assert ic.get_activation_frequency() == [1, 1, 0, 0]

    ic.set_seeds({2})
    assert ic.run_single_simulation(random_seed=1) == 2
    assert ic.get_activated_nodes() == {2, 3}
    assert ic.get_activation_frequency() == [1, 1, 1, 1]


def test_activation_recording_single_and_multithread_consistent():
    g = IMGraph([(0, 1), (1, 2), (2, 3)], weights=1.0, directed=True)
    serial = IndependentCascadeModel(
        g, {0}, record_activated=True, record_activation_frequency=True
    )
    parallel = IndependentCascadeModel(
        g, {0}, record_activated=True, record_activation_frequency=True
    )
    avg_serial = serial.run_monte_carlo_diffusion(20, random_seed=7)
    avg_parallel = parallel.run_monte_carlo_diffusion(
        20, random_seed=7, use_multithread=True, num_threads=2
    )
    assert avg_serial == pytest.approx(avg_parallel)
    assert serial.get_activated_nodes() == parallel.get_activated_nodes()
    assert serial.get_activation_frequency() == parallel.get_activation_frequency()


def test_negative_random_seed_raises_value_error():
    g = IMGraph([(0, 1)], directed=True)
    ic = IndependentCascadeModel(g, {0})
    with pytest.raises(ValueError):
        ic.run_single_simulation(random_seed=-1)
    with pytest.raises(ValueError):
        ic.run_monte_carlo_diffusion(10, random_seed=-1)
    with pytest.raises(ValueError):
        SusceptibleInfectedModel(g, {0}, beta=1.0, max_steps=0).run_single_simulation(-1)


def test_global_seed_controls_ris_and_custom_models():
    g = IMGraph([(0, 1), (1, 2), (0, 2), (2, 3)], directed=True)
    pynetim.random.seed(42)
    try:
        base_global = BaseRISAlgorithm(g, "IC", verbose=False).run(2, 20)
        base_explicit = BaseRISAlgorithm(g, "IC", random_seed=42).run(2, 20)
        assert base_global == base_explicit

        imm_global = IMMAlgorithm(g, "IC").run(2)
        imm_explicit = IMMAlgorithm(g, "IC", random_seed=42).run(2)
        assert imm_global == imm_explicit
    finally:
        pynetim.random.clear_seed()


# ---------------------------------------------------------------------------
# RIS algorithms
# ---------------------------------------------------------------------------

def test_ris_k_greater_than_num_nodes_terminates():
    g = IMGraph([(0, 1), (1, 2)], directed=True)
    n = g.num_nodes

    assert BaseRISAlgorithm(g, "IC", random_seed=1).run(n + 10, 20) == set(range(n))
    assert IMMAlgorithm(g, "IC", random_seed=1).run(n + 10) == set(range(n))
    assert TIMAlgorithm(g, "IC", random_seed=1).run(n + 10) == set(range(n))
    assert TIMPlusAlgorithm(g, "IC", random_seed=1).run(n + 10) == set(range(n))
    assert OPIMAlgorithm(g, "IC", random_seed=1).run(n + 10, 20) == set(range(n))
    assert OPIMCAlgorithm(g, "IC", random_seed=1).run(n + 10, 0.5) == set(range(n))


def test_opimc_rejects_invalid_epsilon_and_single_node_imms():
    g = IMGraph([(0, 1)], directed=True)
    with pytest.raises(ValueError):
        OPIMCAlgorithm(g, "IC", random_seed=1).run(1, 0.0)
    with pytest.raises(ValueError):
        OPIMCAlgorithm(g, "IC", random_seed=1).run(1, 1.0)

    g1 = IMGraph([], num_nodes=1)
    assert IMMAlgorithm(g1, "IC", random_seed=1).run(3) == {0}
    assert TIMAlgorithm(g1, "IC", random_seed=1).run(3) == {0}
    assert TIMPlusAlgorithm(g1, "IC", random_seed=1).run(3) == {0}


# ---------------------------------------------------------------------------
# BaseMultiprocessDiffusionModel
# ---------------------------------------------------------------------------

class _SimpleDeterministicModel(BaseMultiprocessDiffusionModel):
    def run_single_trial(self, seeds, random_seed):
        activated = set(seeds)
        frequency = [0] * self.graph.num_nodes
        for seed in seeds:
            frequency[seed] += 1
        return len(activated), activated, frequency


def test_multiprocess_model_preserves_isolated_nodes():
    g = IMGraph([], num_nodes=5)
    model = _SimpleDeterministicModel(g, {0, 4})
    avg, freq = model.run_monte_carlo_with_frequency(
        mc_rounds=20, num_processes=2, random_seed=11
    )
    assert avg == pytest.approx(2.0)
    assert freq == [20, 0, 0, 0, 20]

    with pytest.raises(ValueError):
        model.set_seeds({5})
    with pytest.raises(ValueError):
        model.run_monte_carlo_diffusion(0)
    with pytest.raises(ValueError):
        model.run_monte_carlo_diffusion(10, random_seed=-1)
