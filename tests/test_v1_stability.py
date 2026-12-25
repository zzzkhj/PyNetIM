import random

import numpy as np
import pytest

from pynetim import (
    IMGraph,
    SIMBAAlgorithm as TopLevelSIMBAAlgorithm,
    SusceptibleInfectedModel,
)
from pynetim.algorithms import (
    BetweennessCentralityAlgorithm,
    ClosenessCentralityAlgorithm,
    CoreQAlgorithm,
    DegreeCentralityAlgorithm,
    DegreeDiscountAlgorithm,
    EigenvectorCentralityAlgorithm,
    GATSHAlgorithm,
    GreedyAlgorithm,
    CELFAlgorithm,
    CELFPlusAlgorithm,
    IMInfectorAlgorithm,
    KShellDecompositionAlgorithm,
    OPIMAlgorithm,
    OPIMCAlgorithm,
    PageRankAlgorithm,
    RLSetGWOAlgorithm,
    SADPEAAlgorithm,
    SIMBAAlgorithm,
    SingleDiscountAlgorithm,
    TCQAlgorithm,
    VoteRankAlgorithm,
)
from pynetim.embedding import DeepWalk, Inf2Vec, Node2Vec, Struc2Vec
from pynetim.evaluation import (
    neighbor_coverage,
    reachability,
    ranking_stability,
    seed_diversity,
    top_k_accuracy,
)
from pynetim.graph import (
    generate_ba_graph,
    generate_er_graph,
    generate_ws_graph,
    set_const_weights,
    set_edge_weights_dict,
    set_edge_weights,
    set_tv_weights,
    set_uniform_weights,
)
from pynetim.timing import measure_runtime_multiple_runs
from pynetim.utils import compute_sir_beta, load_edgelist, shortest_path_length


def _tiny_graph():
    return IMGraph(
        [(0, 1, 0.5), (1, 2, 0.5), (2, 0, 0.5)],
        directed=True,
        num_nodes=4,
    )


def test_heuristic_negative_k_and_stale_seeds():
    graph = _tiny_graph()
    classes = [
        DegreeCentralityAlgorithm,
        PageRankAlgorithm,
        VoteRankAlgorithm,
        KShellDecompositionAlgorithm,
        BetweennessCentralityAlgorithm,
        ClosenessCentralityAlgorithm,
        EigenvectorCentralityAlgorithm,
        SingleDiscountAlgorithm,
        DegreeDiscountAlgorithm,
        GATSHAlgorithm,
    ]
    for cls in classes:
        kwargs = dict(device='cpu') if cls is GATSHAlgorithm else {}
        algo = cls(graph, **kwargs)
        assert len(algo.run(2)) == 2
        assert algo.run(0) == set()
        assert algo.seeds == []
        assert algo.run(-1) == set()
        assert algo.seeds == []

    assert DegreeCentralityAlgorithm(graph).run(10) == set(range(graph.num_nodes))
    assert KShellDecompositionAlgorithm(graph).run(0) == set()
    assert BetweennessCentralityAlgorithm(graph).run(-5) == set()
    assert EigenvectorCentralityAlgorithm(graph).run(0) == set()

    empty = IMGraph([], directed=True, num_nodes=0)
    for cls in classes:
        kwargs = dict(device='cpu') if cls is GATSHAlgorithm else {}
        assert cls(empty, **kwargs).run(2) == set()

    with pytest.raises(ValueError):
        BetweennessCentralityAlgorithm(graph, sample_size=0)
    sampled = BetweennessCentralityAlgorithm(graph, sample_size=2, random_seed=7).run(2)
    sampled2 = BetweennessCentralityAlgorithm(graph, sample_size=2, random_seed=7).run(2)
    assert sampled == sampled2


def test_simulation_guards_and_validation():
    graph = _tiny_graph()
    for cls in (GreedyAlgorithm, CELFAlgorithm, CELFPlusAlgorithm):
        algo = cls(graph, diffusion_model='IC')
        assert len(algo.run(2, mc_rounds=2, show_progress=False, random_seed=1)) == 2
        assert algo.run(0) == set()
        assert algo.seeds == []
        assert algo.run(-1) == set()
        assert algo.seeds == []

        with pytest.raises(ValueError):
            algo.run(2, mc_rounds=0, show_progress=False)
        with pytest.raises(ValueError):
            algo.run(2, mc_rounds=1, use_multithread=False, num_threads=0, show_progress=False)


def test_graph_generators_preserve_nodes_validate_and_do_not_mutate_global_rng():
    g = generate_er_graph(5, 0.0, random_seed=1)
    assert g.num_nodes == 5 and g.num_edges == 0
    assert generate_er_graph(0, 0.5).num_nodes == 0
    for n, p in [(-1, 0.1), (5, 1.1), (5, -0.1), (5, float('nan'))]:
        with pytest.raises(ValueError):
            generate_er_graph(n, p)

    ba = generate_ba_graph(6, 2, directed=True, random_seed=3)
    assert ba.num_nodes == 6
    assert ba.num_edges == 1 + 2 * (6 - 2)
    for n, m in [(1, 1), (5, 0), (5, 5), (5, -1)]:
        with pytest.raises(ValueError):
            generate_ba_graph(n, m)

    ws_empty = generate_ws_graph(5, 0, 0.1, random_seed=2)
    assert ws_empty.num_nodes == 5 and ws_empty.num_edges == 0
    ws = generate_ws_graph(5, 2, 1.0, directed=True, random_seed=4)
    assert ws.num_nodes == 5
    with pytest.raises(ValueError):
        generate_ws_graph(5, 3, 0.1)
    with pytest.raises(ValueError):
        generate_ws_graph(5, 6, 0.1)
    with pytest.raises(ValueError):
        generate_ws_graph(5, 2, 1.5)

    random.seed(12345)
    expected = random.random()
    random.seed(12345)
    generate_er_graph(10, 0.3, random_seed=7)
    generate_ws_graph(10, 2, 0.2, random_seed=7)
    assert random.random() == expected


def test_graph_weights_validation_reproducibility_and_atomic_dict():
    g = generate_er_graph(6, 1.0, directed=False, random_seed=1)
    g2 = generate_er_graph(6, 1.0, directed=False, random_seed=1)
    set_tv_weights(g, [0.1, 0.5, 0.9], random_seed=11)
    set_tv_weights(g2, [0.1, 0.5, 0.9], random_seed=11)
    for u, v in g.edges.keys():
        assert g.get_edge_weight(u, v) == g2.get_edge_weight(u, v)

    set_uniform_weights(g, 0.05, 0.5, random_seed=12)
    set_uniform_weights(g2, 0.05, 0.5, random_seed=12)
    for u, v in g.edges.keys():
        assert g.get_edge_weight(u, v) == g2.get_edge_weight(u, v)

    with pytest.raises(ValueError):
        set_const_weights(g, 0.0)
    with pytest.raises(ValueError):
        set_tv_weights(g, [])
    with pytest.raises(ValueError):
        set_uniform_weights(g, 0.5, 0.1)

    before = {(u, v): g.get_edge_weight(u, v) for (u, v) in g.edges.keys()}
    first_edge = next(iter(before))
    missing_edge = (99, 100)
    with pytest.raises(ValueError):
        set_edge_weights_dict(g, {first_edge: 0.3, missing_edge: 0.4})
    for edge, weight in before.items():
        assert g.get_edge_weight(*edge) == weight

    set_edge_weights(g, weight_type='const', const_value=0.25)
    for u, v in g.edges.keys():
        assert g.get_edge_weight(u, v) == pytest.approx(0.25)


def test_graph_utils_validation(tmp_path):
    with pytest.raises(ValueError):
        compute_sir_beta(IMGraph([], directed=True, num_nodes=0))
    with pytest.raises(ValueError):
        compute_sir_beta(IMGraph([], directed=True, num_nodes=3))
    with pytest.raises(ValueError):
        compute_sir_beta(_tiny_graph(), gamma=0)

    path = tmp_path / "edges.txt"
    path.write_text("0 1\n1 2\n", encoding="utf-8")
    graph = load_edgelist(str(path), skip_lines=10, directed=False)
    assert graph.num_nodes == 0
    with pytest.raises(ValueError):
        load_edgelist(str(path), skip_lines=-1)

    with pytest.raises(ValueError):
        shortest_path_length(_tiny_graph(), -1, 0)
    with pytest.raises(ValueError):
        shortest_path_length(_tiny_graph(), 0, 99)

    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data
    data = Data(num_nodes=4)
    from pynetim.utils import from_pyg
    assert from_pyg(data).num_nodes == 4

    # Multi-column edge_attr must explicitly raise an error
    import torch
    data_multi = Data(
        edge_index=torch.tensor([[0, 1], [1, 2]]),
        edge_attr=torch.ones((2, 3)),
        num_nodes=3,
    )
    with pytest.raises(ValueError):
        from_pyg(data_multi)


def test_evaluation_metric_edge_cases():
    with pytest.raises(ValueError):
        top_k_accuracy([0, 1], {0}, k=-1)
    assert top_k_accuracy([0, 1], {0}, k=0) == 0.0

    empty = IMGraph([], directed=True, num_nodes=0)
    assert neighbor_coverage(empty, []) == 0.0
    assert reachability(empty, []) == 0.0
    single = IMGraph([], directed=True, num_nodes=1)
    assert seed_diversity(single, [0]) == 0.0
    assert isinstance(ranking_stability([[0, 1, 2], [0, 1, 2]]), float)


def test_embedding_validation_and_empty_graph():
    empty = IMGraph([], directed=True, num_nodes=0)
    noedge = IMGraph([], directed=True, num_nodes=3)
    for cls in (DeepWalk, Node2Vec, Struc2Vec):
        model = cls(empty, dimensions=4, walk_length=3, num_walks=2, random_seed=1)
        model.train(epochs=1, backend='pytorch')
        assert model.embeddings.shape == (0, 4)

        model_noedge = cls(noedge, dimensions=4, walk_length=3, num_walks=2, random_seed=1)
        model_noedge.train(epochs=1, backend='pytorch')
        assert model_noedge.embeddings.shape == (3, 4)
        if cls in (DeepWalk, Node2Vec):
            assert np.allclose(model_noedge.embeddings, 0.0)

    with pytest.raises(ValueError):
        Node2Vec(_tiny_graph(), dimensions=4, walk_length=3, num_walks=2, p=0)
    with pytest.raises(ValueError):
        Node2Vec(_tiny_graph(), dimensions=4, walk_length=3, num_walks=2, q=-1)
    with pytest.raises(ValueError):
        Struc2Vec(_tiny_graph(), dimensions=4, walk_length=3, num_walks=2, stay_prob=2)
    with pytest.raises(ValueError):
        Inf2Vec(_tiny_graph(), dimensions=4, walk_length=3, num_walks=2, alpha=1.5)
    with pytest.raises(ValueError):
        DeepWalk(_tiny_graph(), dimensions=0)

    model = DeepWalk(_tiny_graph(), dimensions=4, walk_length=3, num_walks=2, random_seed=1)
    model.embeddings = np.zeros((4, 4))
    with pytest.raises(ValueError):
        model.get_embedding(4)
    with pytest.raises(ValueError):
        model.most_similar(-1)

    inf = Inf2Vec(empty, dimensions=4, walk_length=3, num_walks=2, random_seed=1)
    inf.train(epochs=1, backend='pytorch')
    assert inf.source_embeddings.shape == (0, 4)
    assert inf.embeddings.shape == (0, 8)


def test_timing_and_iminfector_validation():
    with pytest.raises(ValueError):
        measure_runtime_multiple_runs(lambda: None, num_runs=0)

    graph = _tiny_graph()
    with pytest.raises(ValueError):
        IMInfectorAlgorithm(
            graph,
            source_embeddings=np.zeros((2, 3)),
            target_embeddings=np.zeros((2, 3)),
        )
    with pytest.raises(ValueError):
        IMInfectorAlgorithm(
            graph,
            source_embeddings=np.zeros((4, 3)),
            target_embeddings=np.zeros((4, 2)),
        )
    bad = np.zeros((4, 3))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        IMInfectorAlgorithm(graph, source_embeddings=bad, target_embeddings=np.zeros((4, 3)))

    emb = np.random.default_rng(1).random((4, 3))
    algo = IMInfectorAlgorithm(graph, source_embeddings=emb, target_embeddings=emb)
    assert len(algo.run(2)) == 2
    assert algo.run(0) == set()
    assert algo.seeds == []


def test_population_and_rl_guards_and_determinism():
    graph = _tiny_graph()
    with pytest.raises(ValueError):
        SADPEAAlgorithm(graph, node_costs={0: 1.0}, pop_size=2, max_iter=1, mc_rounds=1)
    with pytest.raises(ValueError):
        SADPEAAlgorithm(graph, node_costs={0: 0.0, 1: 1.0, 2: 1.0, 3: 1.0}, pop_size=2, max_iter=1, mc_rounds=1)
    with pytest.raises(ValueError):
        SADPEAAlgorithm(graph, pop_size=0, max_iter=1, mc_rounds=1)

    sadpea = SADPEAAlgorithm(graph, pop_size=4, max_iter=1, mc_rounds=1, random_seed=1)
    assert len(sadpea.run(2)) == 2
    assert sadpea.run(0) == set()
    assert sadpea.seeds == []

    for cls in (CoreQAlgorithm, TCQAlgorithm):
        algo = cls(graph, n_candidates=2, episodes=1, random_seed=1)
        assert len(algo.run(2)) == 2
        assert algo.run(0) == set()
        assert algo.seeds == []

    def make_rl():
        return RLSetGWOAlgorithm(
            graph,
            pop_size=4,
            max_iter=1,
            mc_rounds=1,
            pretrained=False,
            device='cpu',
            random_seed=5,
        )
    algo1, algo2 = make_rl(), make_rl()
    assert algo1.run(2) == algo2.run(2)
    assert algo1.run(0) == set()
    assert algo2.run(-1) == set()
    assert algo2.seeds == []


def test_top_level_simba_export():
    assert TopLevelSIMBAAlgorithm is SIMBAAlgorithm


def test_si_default_max_steps_matches_stub():
    graph = IMGraph([(0, 1, 0.5), (1, 2, 0.5)], directed=True)
    si = SusceptibleInfectedModel(graph, {0}, 0.5)
    assert si.run_monte_carlo_diffusion(3, random_seed=1) == 3.0


def test_cpp_ris_edge_cases():
    noedge = IMGraph([], directed=True, num_nodes=4)
    for cls, kwargs, run_kwargs in [
        (OPIMAlgorithm, dict(model='IC', random_seed=1), dict(num_rr_sets=10)),
        (OPIMCAlgorithm, dict(model='IC', random_seed=1), dict(epsilon=0.5)),
    ]:
        algo = cls(noedge, **kwargs)
        seeds = algo.run(2, **run_kwargs)
        assert len(seeds) == 2
        assert algo.run(0, **run_kwargs) == set()

    g = IMGraph([(0, 1, 0.5), (1, 2, 0.5)], directed=True, num_nodes=3)
    with pytest.raises(ValueError):
        OPIMAlgorithm(g, model='IC', random_seed=1).run(2, num_rr_sets=10, delta=1.0)
    with pytest.raises(ValueError):
        OPIMCAlgorithm(g, model='IC', random_seed=1).run(2, epsilon=0.5, delta=1.5)


def test_pdw_local_global_context_matches_paper():
    import random as py_random
    import torch
    from pynetim.algorithms.reinforcement_learning.deep.touplegdd.models import (
        PDWEmbedding,
        get_init_node_embed,
    )

    g = IMGraph([(0, 1), (1, 2), (2, 3), (0, 4)], directed=True)
    model = PDWEmbedding(
        g,
        embedding_dim=4,
        context_length=10,
        alpha=0.5,
        restart_prob=0.15,
        r_hop=5,
        walks_per_node=1,
        num_negative_samples=2,
    )
    assert model.local_size == 5 and model.global_size == 5
    # The global context expands r hops only along outgoing neighbors
    assert set(model.r_hop_out_neighbors(1)) == {2, 3}
    assert set(model.r_hop_out_neighbors(0)) == {1, 2, 3, 4}
    assert model.r_hop_out_neighbors(3) == []
    # The local context is generated by RWR, with length not exceeding alpha * L and containing only reachable outgoing neighbors
    local = model.local_context(0, model.local_size, py_random.Random(0))
    assert len(local) <= model.local_size
    assert set(local) <= {1, 2, 3, 4}
    # alpha controls the local/global ratio
    only_local = PDWEmbedding(g, embedding_dim=4, context_length=4, alpha=1.0, r_hop=1)
    assert only_local.local_size == 4 and only_local.global_size == 0
    only_global = PDWEmbedding(g, embedding_dim=4, context_length=4, alpha=0.0, r_hop=2)
    assert only_global.local_size == 0 and only_global.global_size == 4
    sampled = only_global.global_context(
        only_global.r_hop_out_neighbors(0), 2, py_random.Random(1)
    )
    assert 1 <= len(sampled) <= 2 and set(sampled) <= {1, 2, 4}

    # Returns 2 * embedding_dim dimensions, matching the source/target input of Tripling
    emb = get_init_node_embed(
        g, 1, 'cpu', embedding_dim=4, context_length=4,
        walks_per_node=1, num_negative_samples=1,
    )
    assert emb.shape == (g.num_nodes, 8)
    assert torch.isfinite(emb).all()
    noedge = IMGraph([], directed=True, num_nodes=3)
    emb_empty = get_init_node_embed(noedge, 1, 'cpu', embedding_dim=4)
    assert emb_empty.shape == (3, 8) and torch.isfinite(emb_empty).all()
    assert get_init_node_embed(g, 0, 'cpu', embedding_dim=4).shape == (5, 8)

    with pytest.raises(ValueError):
        PDWEmbedding(g, alpha=1.5)
    with pytest.raises(ValueError):
        PDWEmbedding(g, restart_prob=-0.1)
    with pytest.raises(ValueError):
        PDWEmbedding(g, r_hop=0)
    with pytest.raises(ValueError):
        get_init_node_embed(g, -1, 'cpu', embedding_dim=4)


def test_undirected_self_loop_graph_consistency_and_removal():
    for directed in (True, False):
        g = IMGraph([(0, 0)], directed=directed, num_nodes=2)
        assert g.num_edges == 1
        assert g.out_neighbors(0) == [0]
        assert g.in_neighbors(0) == [0]
        if directed:
            assert g.out_degree(0) == 1 and g.in_degree(0) == 1
        else:
            assert g.out_degree(0) == 1 and g.in_degree(0) == 1
        g.remove_edge(0, 0)
        assert g.num_edges == 0
        assert g.out_neighbors(0) == [] and g.in_neighbors(0) == []

    # Adding/removing undirected non-self-loop edges still keeps both directions consistent
    g = IMGraph([(0, 1)], directed=False, num_nodes=2)
    assert g.out_neighbors(0) == [1] and g.in_neighbors(0) == [1]
    g.remove_edge(0, 1)
    assert g.num_edges == 0 and g.out_neighbors(0) == [] and g.in_neighbors(1) == []


def test_inf2vec_node_index_validation():
    from pynetim.embedding import Inf2Vec

    g = IMGraph([(0, 1), (1, 2), (2, 0)], directed=False)
    model = Inf2Vec(g, dimensions=4, walk_length=4, num_walks=2, random_seed=1)
    model.train(epochs=1, backend='pytorch', window_size=2)

    for bad in (-1, 3):
        with pytest.raises(ValueError):
            model.get_embedding(bad)
        with pytest.raises(ValueError):
            model.get_source_embedding(bad)
        with pytest.raises(ValueError):
            model.get_target_embedding(bad)
        with pytest.raises(ValueError):
            model.get_influence_probability(bad, 0)
        with pytest.raises(ValueError):
            model.get_influence_probability(0, bad)
        with pytest.raises(ValueError):
            model.most_similar(bad)
    for bad in (True, '0', 1.5):
        with pytest.raises(TypeError):
            model.get_embedding(bad)
        with pytest.raises(TypeError):
            model.most_similar(0, bad)


def test_bigdns_pretrained_false_skips_teacher_download(monkeypatch, tmp_path):
    import torch
    from pynetim.algorithms import BiGDNSAlgorithm
    from pynetim.weights import WeightManager

    g = IMGraph([(0, 1), (1, 2), (2, 0)], directed=False, weights=0.5)
    monkeypatch.setattr(WeightManager, '_cache_dir', tmp_path)

    def fail_download(cls, *args, **kwargs):
        raise AssertionError('pretrained=False should not trigger weight download')

    monkeypatch.setattr(WeightManager, '_download_file', classmethod(fail_download))
    algo = BiGDNSAlgorithm(g, pretrained=False, device='cpu', num_features=8)
    assert len(algo.run(2)) == 2


def test_gatsh_hyperparameter_validation():
    from pynetim.algorithms import GATSHAlgorithm
    from pynetim.algorithms.heuristic.gatsh import GATSHModel

    g = IMGraph([(0, 1), (1, 2), (2, 0)], directed=False)
    bad_kwargs = (
        {'hidden_dim': 0},
        {'out_dim': -1},
        {'heads': 0},
        {'dropout': -0.1},
        {'dropout': 1.5},
    )
    for kwargs in bad_kwargs:
        with pytest.raises(ValueError):
            GATSHAlgorithm(g, device='cpu', **kwargs)
    with pytest.raises(ValueError):
        GATSHModel(in_dim=0)


def test_rr_sampling_uses_updated_reverse_edge_weights():
    from pynetim.utils import generate_rr_sets

    g = IMGraph([(0, 1)], weights=1.0, directed=True)
    rrs = generate_rr_sets(g, 100, model='IC', seed=3)
    assert any(set(rr) == {0, 1} for rr in rrs)
    g.update_edge_weight(0, 1, 0.0)
    rrs0 = generate_rr_sets(g, 100, model='IC', seed=3)
    assert all(not (0 in rr and 1 in rr) for rr in rrs0)
    g.remove_edge(0, 1)
    rrs_empty = generate_rr_sets(g, 100, model='IC', seed=3)
    assert all(len(rr) == 1 for rr in rrs_empty)

    gu = IMGraph([(0, 1)], weights=1.0, directed=False, num_nodes=2)
    assert all(len(rr) == 2 for rr in generate_rr_sets(gu, 100, model='IC', seed=5))
    gu.add_edge(0, 1, 0.0)
    assert all(len(rr) == 1 for rr in generate_rr_sets(gu, 100, model='IC', seed=5))
    gu.update_edge_weight(0, 1, 1.0)
    assert all(len(rr) == 2 for rr in generate_rr_sets(gu, 100, model='IC', seed=5))
    gu.remove_edge(1, 0)
    assert gu.num_edges == 0 and gu.in_neighbors(0) == [] and gu.in_neighbors(1) == []
    assert all(len(rr) == 1 for rr in generate_rr_sets(gu, 100, model='IC', seed=5))
