"""Phase 2/3/4 regression tests: Python algorithms, embeddings, evaluation, deep reinforcement learning, and legacy modules."""

import math
import random
from pathlib import Path

import numpy as np
import pytest

import pynetim
from pynetim import IMGraph
from pynetim.algorithms import (
    GreedyAlgorithm,
    CELFAlgorithm,
    CELFPlusAlgorithm,
    VoteRankAlgorithm,
    SingleDiscountAlgorithm,
    DegreeDiscountAlgorithm,
    PageRankAlgorithm,
    ClosenessCentralityAlgorithm,
    CoreQAlgorithm,
    TCQAlgorithm,
    IMInfectorAlgorithm,
    GATSHAlgorithm,
    SADPEAAlgorithm,
    RLSetGWOAlgorithm,
    ToupleGDDAlgorithm,
    S2VDQNAlgorithm,
)
from pynetim.evaluation import (
    average_shortest_distance,
    top_k_overlap,
    mean_centrality,
    ranking_distance,
)


class _RecorderModel:
    """Fake diffusion model for verifying call counts and results of heuristic algorithms."""

    calls = 0

    def __init__(self, graph, seeds):
        self.graph = graph
        self.seeds = set(seeds)

    def run_monte_carlo_diffusion(self, mc_rounds, random_seed=None, use_multithread=False, num_threads=0, normalize=False):
        _RecorderModel.calls += 1
        return float(len(self.seeds))


# ---------------------------------------------------------------------------
# Simulation-based heuristics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("algo_cls", [GreedyAlgorithm, CELFAlgorithm, CELFPlusAlgorithm])
def test_simulation_algorithms_clamp_k_and_match_greedy(algo_cls):
    g = IMGraph([(0, 1), (1, 2)], directed=True)
    algo = algo_cls(g, diffusion_model='IC')
    seeds = algo.run(10, mc_rounds=5, random_seed=1, show_progress=False)
    assert seeds == {0, 1, 2}

    empty = algo_cls(IMGraph([], num_nodes=0), diffusion_model='IC')
    assert empty.run(3, mc_rounds=2, random_seed=1, show_progress=False) == set()

    zero = algo_cls(g, diffusion_model='IC')
    assert zero.run(0, mc_rounds=2, random_seed=1, show_progress=False) == set()


def test_greedy_reuses_avg_without_per_iteration(monkeypatch):
    g = IMGraph([(0, 1), (1, 2)], directed=True)
    _RecorderModel.calls = 0
    algo = GreedyAlgorithm(g, diffusion_model='IC')
    monkeypatch.setattr(algo, 'diffusion_model', _RecorderModel)
    seeds = algo.run(2, mc_rounds=1, random_seed=1, show_progress=False)
    assert len(seeds) == 2
    # Each round computes avg_without once + one avg_with per candidate: (1+3)+(1+2)=7
    assert _RecorderModel.calls == 7


# ---------------------------------------------------------------------------
# Classic heuristics
# ---------------------------------------------------------------------------

def test_voterank_and_discount_handle_large_k():
    g = IMGraph([(0, 1), (1, 2)], directed=False)
    for cls in (VoteRankAlgorithm, SingleDiscountAlgorithm, DegreeDiscountAlgorithm):
        algo = cls(g)
        assert algo.run(10) == {0, 1, 2}
        assert algo.run(0) == set()
        assert cls(IMGraph([], num_nodes=0)).run(5) == set()


def test_pagerank_weights_and_dangling_mass():
    g = IMGraph([(0, 1), (0, 2)], weights=[9.0, 1.0], directed=True)
    algo = PageRankAlgorithm(g, damping=0.85)
    assert algo.run(2) == {1, 2}
    pr = algo.pr
    assert sum(pr.values()) == pytest.approx(1.0, abs=1e-6)
    assert pr[1] > pr[2]

    dangling = IMGraph([(0, 1), (1, 0), (2, 2)], directed=True)
    group = PageRankAlgorithm(dangling, damping=0.85)
    group.run(3)
    assert sum(group.pr.values()) == pytest.approx(1.0, abs=1e-6)


def test_closeness_reachable_scaling_and_degree_centrality():
    g = IMGraph([(0, 1)], directed=True, num_nodes=3)
    # Node 0 can reach node 1: reachable=1, total=1, n=3 => (1/1)*(1/2)=0.5
    algo = ClosenessCentralityAlgorithm(g)
    algo.run(3)
    assert algo.closeness[0] == pytest.approx(0.5)
    assert algo.closeness[1] == pytest.approx(0.0)

    assert mean_centrality(g, {0}, 'degree') == pytest.approx(1.0 / 2.0)
    assert mean_centrality(g, {0}, 'out_degree') == pytest.approx(1.0 / 2.0)
    assert mean_centrality(g, {1}, 'in_degree') == pytest.approx(1.0 / 2.0)
    assert mean_centrality(IMGraph([], num_nodes=1), {0}) == 0.0


def test_gatsh_deterministic_cpu_and_k_clamp():
    g = IMGraph([(0, 1), (1, 2), (2, 0), (0, 2)], directed=True)
    a = GATSHAlgorithm(g, hidden_dim=8, out_dim=8, heads=2, dropout=0.0, device='cpu', random_seed=7)
    b = GATSHAlgorithm(g, hidden_dim=8, out_dim=8, heads=2, dropout=0.0, device='cpu', random_seed=7)
    assert a.run(10) == b.run(10)
    assert a.run(2) == b.run(2)
    assert len(a.run(2)) == 2
    assert GATSHAlgorithm(IMGraph([], num_nodes=0), device='cpu').run(3) == set()


# ---------------------------------------------------------------------------
# CoreQ / TCQ / IMInfector
# ---------------------------------------------------------------------------

def test_coreq_tcq_local_rng_and_empty_graph():
    g = IMGraph([(0, 1), (1, 2), (2, 3), (0, 3)], directed=True)
    random.seed(123)
    np.random.seed(123)
    py_state = random.getstate()
    np_state = np.random.get_state()

    c1 = CoreQAlgorithm(g, n_candidates=2, episodes=3, random_seed=5)
    c2 = CoreQAlgorithm(g, n_candidates=2, episodes=3, random_seed=5)
    assert c1.run(2) == c2.run(2)
    assert random.getstate() == py_state
    assert np_state[0] == np.random.get_state()[0] and (np_state[1] == np.random.get_state()[1]).all()

    t1 = TCQAlgorithm(g, n_candidates=2, episodes=3, random_seed=5)
    t2 = TCQAlgorithm(g, n_candidates=2, episodes=3, random_seed=5)
    assert t1.run(2) == t2.run(2)
    assert random.getstate() == py_state
    assert np_state[0] == np.random.get_state()[0] and (np_state[1] == np.random.get_state()[1]).all()

    assert CoreQAlgorithm(g, n_candidates=2, episodes=2, random_seed=1).run(10) == {0, 1, 2, 3}
    assert TCQAlgorithm(g, n_candidates=2, episodes=2, random_seed=1).run(10) == {0, 1, 2, 3}

    empty = IMGraph([], num_nodes=0)
    assert CoreQAlgorithm(empty, n_candidates=2, episodes=2, random_seed=1).run(3) == set()
    assert TCQAlgorithm(empty, n_candidates=2, episodes=2, random_seed=1).run(3) == set()


def test_tcq_activation_probability_uses_in_neighbors():
    g = IMGraph([(0, 2), (1, 2)], directed=True)
    algo = TCQAlgorithm(g, n_candidates=2, episodes=1, random_seed=1)
    # Node 2 has no outgoing edges, only incoming edges from 0 and 1; as a target node its activation probability should be greater than 0
    assert algo._compute_activation_probability(2, {0}) > 0.0
    assert algo._compute_activation_probability(2, set()) == 0.0


def test_iminfector_empty_k_clamp_and_weights():
    g = IMGraph([(0, 1), (1, 2)], directed=True)
    rng = np.random.default_rng(1)
    s = rng.normal(size=(3, 4))
    t = rng.normal(size=(3, 4))
    algo = IMInfectorAlgorithm(g, source_embeddings=s, target_embeddings=t)
    assert algo.run(10) == {0, 1, 2}
    for u in range(3):
        for v in range(3):
            p = algo.get_influence_probability(u, v)
            assert 0.0 <= p <= 1.0
    for w in algo.get_influence_weights().values():
        assert 0.0 <= w <= 1.0

    empty = IMGraph([], num_nodes=0)
    e = IMInfectorAlgorithm(empty, source_embeddings=np.zeros((0, 4)), target_embeddings=np.zeros((0, 4)))
    assert e.run(3) == set()


# ---------------------------------------------------------------------------
# Population algorithms
# ---------------------------------------------------------------------------

def test_sadpea_single_node_dense_and_exact_k():
    g1 = IMGraph([], num_nodes=1)
    a1 = SADPEAAlgorithm(
        g1, pop_size=2, max_iter=1, mc_rounds=1,
        sa_initial_temp=10, sa_final_temp=1, sa_cooling_coeff=2,
        sa_iterations_per_temp=2, random_seed=1,
    )
    assert a1.run(1) == {0}

    g = IMGraph([(0, 1), (1, 2), (2, 3), (0, 3)], directed=True)
    random.seed(9)
    np.random.seed(9)
    py_state = random.getstate()
    np_state = np.random.get_state()
    algo = SADPEAAlgorithm(
        g, pop_size=3, max_iter=2, mc_rounds=2,
        sa_initial_temp=20, sa_final_temp=1, sa_cooling_coeff=2,
        sa_iterations_per_temp=2, random_seed=7,
    )
    seeds = algo.run(10)
    assert seeds == {0, 1, 2, 3}
    assert random.getstate() == py_state
    assert np_state[0] == np.random.get_state()[0] and (np_state[1] == np.random.get_state()[1]).all()

    assert SADPEAAlgorithm(IMGraph([], num_nodes=0), pop_size=2, max_iter=1, random_seed=1).run(2) == set()


def test_rlsetgwo_k_clamp_empty_and_doc_name():
    g = IMGraph([(0, 1), (1, 2), (2, 0)], directed=False)
    algo = RLSetGWOAlgorithm(
        g, pop_size=2, max_iter=1, mc_rounds=2, batch_size=2,
        device='cpu', random_seed=3,
    )
    seeds = algo.run(10)
    assert seeds == {0, 1, 2}
    assert isinstance(algo.seeds, list)
    assert RLSetGWOAlgorithm(
        IMGraph([], num_nodes=0), pop_size=2, max_iter=1, mc_rounds=1,
        device='cpu', random_seed=1,
    ).run(3) == set()
    import pynetim.algorithms.population.rlsetgwo as rlmod
    assert 'from pynetim.algorithms.population import RLSetGWOAlgorithm' in rlmod.__doc__


# ---------------------------------------------------------------------------
# Graph embeddings
# ---------------------------------------------------------------------------

def test_embedding_reproducibility_and_most_similar():
    from pynetim.embedding import DeepWalk, Node2Vec, Struc2Vec, Inf2Vec

    g = IMGraph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], directed=False)
    for cls in (DeepWalk, Node2Vec):
        a = cls(g, dimensions=8, walk_length=8, num_walks=2, random_seed=11)
        a.train(epochs=1, backend='gensim')
        b = cls(g, dimensions=8, walk_length=8, num_walks=2, random_seed=11)
        b.train(epochs=1, backend='gensim')
        assert np.allclose(a.get_all_embeddings(), b.get_all_embeddings())

    a = DeepWalk(g, dimensions=8, walk_length=8, num_walks=2, random_seed=11)
    a.train(epochs=1, backend='pytorch')
    b = DeepWalk(g, dimensions=8, walk_length=8, num_walks=2, random_seed=11)
    b.train(epochs=1, backend='pytorch')
    assert np.allclose(a.get_all_embeddings(), b.get_all_embeddings())

    # Even if all embeddings are zero, most_similar should not return the node itself
    a.embeddings = np.zeros_like(a.embeddings)
    similar = a.most_similar(0, topn=2)
    assert len(similar) == 2 and all(idx != 0 for idx, _ in similar)

    s = Struc2Vec(g, dimensions=4, walk_length=6, num_walks=1, stay_prob=0.0, random_seed=1)
    s._compute_structural_distances()
    s._create_context_graph()
    walk = s._do_walk(0)
    assert len(walk) == s.walk_length

    cascades = [[0, 1, 2], [1, 3], [2, 0, 3]]
    i0 = Inf2Vec(g, cascades=cascades, dimensions=8, walk_length=4, num_walks=1, random_seed=5, alpha=0.0)
    i0.train(epochs=1, backend='pytorch')
    i1 = Inf2Vec(g, cascades=cascades, dimensions=8, walk_length=4, num_walks=1, random_seed=5, alpha=1.0)
    i1.train(epochs=1, backend='pytorch')
    assert len(i0._walks) > 0 and len(i1._walks) > 0
    i2 = Inf2Vec(g, cascades=cascades, dimensions=8, walk_length=4, num_walks=1, random_seed=5, alpha=1.0)
    i2.train(epochs=1, backend='pytorch')
    assert np.allclose(i1.source_embeddings, i2.source_embeddings)
    assert np.allclose(i1.target_embeddings, i2.target_embeddings)

    for u in range(g.num_nodes):
        probs = [i1.get_influence_probability(u, v) for v in range(g.num_nodes)]
        assert all(0.0 <= p <= 1.0 for p in probs)
    weights = i1.get_influence_weights()
    assert all(0.0 <= w <= 1.0 for w in weights.values())


# ---------------------------------------------------------------------------
# Evaluation metrics and weight management
# ---------------------------------------------------------------------------

def test_evaluation_edge_cases():
    g = IMGraph([(0, 1), (2, 0), (2, 3)], directed=True, num_nodes=4)
    # 0 and 2 are reachable one-way/both ways; the result should not depend on set order
    assert average_shortest_distance(g, {0, 2}) == pytest.approx(average_shortest_distance(g, {2, 0}))
    # Nodes 1 and 3 are unreachable from each other in both directions
    assert average_shortest_distance(g, {1, 3}) == -1.0
    assert average_shortest_distance(g, {0}) == 0.0

    assert top_k_overlap([], [], 3) == 0.0
    assert ranking_distance([], []) == 0.0
    assert ranking_distance([0, 1, 2], [2, 1, 0]) == pytest.approx(1.0)


def test_weight_manager_atomic_download_and_md5(monkeypatch, tmp_path):
    from pynetim.weights import weight_manager as wm
    from pynetim.weights import WeightManager

    src = tmp_path / "src.bin"
    src.write_bytes(b"hello weights")
    md5 = WeightManager._compute_md5(src)

    monkeypatch.setattr(WeightManager, "_cache_dir", tmp_path / "cache")
    monkeypatch.setattr(wm, "WEIGHTS_CONFIG", {
        "good.bin": {"filename": "good.bin", "url": src.as_uri(), "md5": md5},
        "bad.bin": {"filename": "bad.bin", "url": src.as_uri(), "md5": "deadbeef"},
    })

    p = WeightManager.get_weights_path("good.bin", verbose=False)
    assert p.read_bytes() == b"hello weights"
    assert not (p.parent / "good.bin.part").exists()

    # A corrupted cache is detected and re-downloaded
    p.write_bytes(b"corrupted")
    p2 = WeightManager.get_weights_path("good.bin", verbose=False)
    assert p2.read_bytes() == b"hello weights"

    with pytest.raises(RuntimeError):
        WeightManager.get_weights_path("bad.bin", verbose=False)
    assert not (p.parent / "bad.bin").exists()
    assert not (p.parent / "bad.bin.part").exists()


# ---------------------------------------------------------------------------
# Deep reinforcement learning
# ---------------------------------------------------------------------------

def test_drl_imports_do_not_mutate_global_rng_and_device_auto():
    from pynetim.algorithms.reinforcement_learning.deep.touplegdd.trainer import (
        ToupleGDDTrainer,
        S2VDQNTrainer,
    )
    import torch

    random.seed(5)
    state = random.getstate()
    # Re-importing should not reset the global random seed
    import importlib
    import pynetim.algorithms.reinforcement_learning.deep.touplegdd.models as models
    importlib.reload(models)
    assert random.getstate() == state

    t = ToupleGDDTrainer(device='auto', pretrain_episodes=0, episodes_per_epoch=1, batch_size=2)
    assert t.device.type in ('cpu', 'cuda')
    t2 = S2VDQNTrainer(device='auto', pretrain_episodes=0, episodes_per_epoch=1, batch_size=2)
    assert t2.device.type in ('cpu', 'cuda')


def test_s2v_undirected_forward_immutable_and_batch_offset():
    import torch
    from torch_geometric.data import Data, Batch
    from pynetim.algorithms.reinforcement_learning.deep.touplegdd.models import S2V_DQN
    from pynetim.algorithms.reinforcement_learning.deep.touplegdd.trainer import S2VDQNTrainer

    g = IMGraph([(0, 1), (1, 2)], directed=False)
    algo = S2VDQNAlgorithm(g, pretrained=False, device='cpu')
    assert algo.run(5) == {0, 1, 2}
    assert algo._cached_edge_attr.shape[0] == len(list(g.edges.keys()))

    edges = list(g.edges.keys())
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    data = Data(
        x=torch.ones(3, 2),
        edge_index=edge_index,
        edge_attr=torch.ones(len(edges), 4),
    )
    model = S2V_DQN(reg_hidden=4, embed_dim=4, node_dim=2, edge_dim=4, T=1, w_scale=0.1)
    x0 = data.x.clone()
    e0 = data.edge_attr.clone()
    out = model(Batch.from_data_list([data]))
    assert out.shape[0] == 3
    assert torch.equal(data.x, x0) and torch.equal(data.edge_attr, e0)

    trainer = S2VDQNTrainer(device='auto', pretrain_episodes=0, episodes_per_epoch=1, batch_size=2)
    batch = trainer._create_batch(
        [g, g],
        [torch.zeros(3), torch.zeros(3)],
        [torch.tensor([2]), torch.tensor([1])],
    )
    assert batch.y.tolist() == [2, 1 + 3]


def test_pdw_embedding_complete_graph_and_im_environment_reward():
    import torch
    from pynetim.algorithms.reinforcement_learning.deep.touplegdd.models import PDWEmbedding
    from pynetim.algorithms.reinforcement_learning.deep.touplegdd.environment import IMEnvironment
    from pynetim.algorithms.reinforcement_learning.deep.bigdn.environment import GraphEnvironment

    complete = IMGraph([(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)], directed=True)
    model = PDWEmbedding(
        complete, embedding_dim=4, context_length=10, alpha=0.5, r_hop=5,
        walks_per_node=1, num_negative_samples=2, restart_prob=0.15,
    )
    pos, neg = model.sample([0, 1, 2])
    assert pos.numel() > 0
    assert pos.shape[1] == 2 and neg.shape[1] == 2
    loss = model.loss(pos, neg)
    assert torch.isfinite(loss) and loss.requires_grad

    g = IMGraph([(0, 1), (1, 2)], weights=[0.0, 0.0], directed=True)
    env = IMEnvironment(g, 2, method='MC', num_trials=5)
    env.reset()
    env.step(0)
    r2, done = env.step(1)
    assert len(env.rewards) == 2
    assert env.rewards[0] == pytest.approx(1.0)
    assert env.rewards[1] == pytest.approx(1.0)

    genv = GraphEnvironment([g], k=2, method='RR', num_trials=10)
    genv.reset()
    assert len(genv._rr_sets) > 0


def test_bigdn_iterative_selection_and_student_agent_update():
    import torch
    from pynetim.algorithms.reinforcement_learning.deep.bigdn.base import BiGDNBaseAlgorithm
    from pynetim.algorithms.reinforcement_learning.deep.bigdn.agent import StudentAgent
    from pynetim.algorithms.reinforcement_learning.deep.bigdn.models import QValueNet

    g = IMGraph([(0, 1), (1, 2)], directed=True)

    class Dummy:
        verbose = False
        graph = g

        def _compute_q_values(self, state):
            return torch.arange(3, dtype=torch.float32)

        def _mask_selected(self, q_values, state):
            mask = torch.tensor([s == 1 for s in state], dtype=torch.bool)
            return q_values.masked_fill(mask, -1e10)

        def _update_state(self, state, node):
            state[node] = 1
            return state

    selected = BiGDNBaseAlgorithm._select_iterative(Dummy(), 10, [0, 0, 0])
    assert isinstance(selected, list) and selected == [2, 1, 0]

    agent = StudentAgent(num_features=16, device=torch.device('cpu'), teacher=QValueNet(16), ntype='DDQN')
    loss = agent.update(
        states=[[0, 0, 0], [0, 0, 0]],
        actions=[2, 1],
        rewards=[0.1, 0.2],
        next_states=[[1, 0, 0], [0, 1, 0]],
        graphs=[g, g],
        dones=[0, 0],
    )
    assert torch.isfinite(torch.as_tensor(loss))


def test_touplegdd_algorithm_default_pdw_and_random_option():
    g = IMGraph([(0, 1), (1, 2), (2, 0)], directed=False)
    # Uses the paper's PDW local/global context embedding by default (consistent with the trainer), and inference does not raise errors
    a = ToupleGDDAlgorithm(g, pretrained=False, device='cpu', pdw_epochs=1)
    assert a.run(5) == {0, 1, 2}
    b = ToupleGDDAlgorithm(g, pretrained=False, device='cpu', use_pdw=False)
    assert len(b.run(2)) == 2
