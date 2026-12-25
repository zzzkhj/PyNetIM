"""GPU regression tests: run on servers with CUDA (automatically skipped when no local GPU is available)."""

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
]


def _small_graph():
    from pynetim import IMGraph
    return IMGraph([(0, 1), (1, 2), (2, 0), (0, 2)], directed=True)


def test_gpu_gatsh_constraint_device_and_determinism():
    from pynetim.algorithms import GATSHAlgorithm
    g = _small_graph()
    a = GATSHAlgorithm(g, hidden_dim=8, out_dim=8, heads=2, dropout=0.0, device='cuda', random_seed=11)
    b = GATSHAlgorithm(g, hidden_dim=8, out_dim=8, heads=2, dropout=0.0, device='cuda', random_seed=11)
    assert a.run(3) == b.run(3)
    assert len(a.run(10)) == g.num_nodes


def test_gpu_touplegdd_and_s2v_inference():
    from pynetim import IMGraph
    from pynetim.algorithms import ToupleGDDAlgorithm, S2VDQNAlgorithm

    g = IMGraph([(0, 1), (1, 2), (2, 0)], directed=False)
    t = ToupleGDDAlgorithm(g, pretrained=False, device='cuda', use_pdw=False)
    assert len(t.run(2)) == 2

    s = S2VDQNAlgorithm(g, pretrained=False, device='cuda')
    assert len(s.run(10)) == g.num_nodes


def test_gpu_simba_training_and_search():
    from pynetim import IMGraph
    from pynetim.algorithms import SIMBAAlgorithm

    g = IMGraph([(0, 1, 0.5), (1, 2, 0.5), (2, 0, 0.5), (0, 3, 0.5)], directed=True)
    algo = SIMBAAlgorithm(
        g,
        diffusion_model='IC',
        device='cuda',
        num_samples=4,
        mc_rounds=2,
        epochs=2,
        batch_size=2,
        search_iterations=2,
        search_batch_size=2,
        random_seed=3,
    )
    seeds = algo.run(2)
    assert len(seeds) == 2
    assert seeds <= {0, 1, 2, 3}


def test_gpu_embedding_pytorch_backend():
    from pynetim import IMGraph
    from pynetim.embedding import DeepWalk

    g = IMGraph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], directed=False)
    model = DeepWalk(g, dimensions=8, walk_length=6, num_walks=2, random_seed=7)
    model.train(epochs=2, backend='pytorch')
    assert model.embeddings is not None
    assert model.embeddings.shape == (g.num_nodes, 8)
    assert abs(model.embeddings).sum() > 0


def test_gpu_him_training_and_selection():
    from pynetim import IMGraph
    from pynetim.algorithms import HIMAlgorithm

    g = IMGraph([(0, 1, 0.5), (1, 2, 0.5), (2, 0, 0.5), (0, 3, 0.5)], directed=False)
    kwargs = dict(
        device='cuda',
        dim=8,
        num_negs=2,
        epochs=2,
        batch_size=4,
        num_instances=2,
        random_seed=21,
    )
    a = HIMAlgorithm(g, **kwargs)
    b = HIMAlgorithm(g, **kwargs)
    seeds_a = a.run(2)
    seeds_b = b.run(2)
    assert len(seeds_a) == 2
    assert seeds_a == seeds_b
    assert next(a.model.parameters()).device.type == 'cuda'


def test_gpu_hyres_pretraining_and_inference():
    from pynetim import IMGraph
    from pynetim.algorithms import HyRESAlgorithm

    g = IMGraph([(0, 1, 0.5), (1, 2, 0.5), (2, 0, 0.5), (0, 3, 0.5)], directed=False)
    kwargs = dict(
        device='cuda',
        hidden_dim=8,
        epochs=2,
        inference_mode='fast',
        random_seed=22,
    )
    a = HyRESAlgorithm(g, **kwargs)
    b = HyRESAlgorithm(g, **kwargs)
    seeds_a = a.run(2)
    seeds_b = b.run(2)
    assert len(seeds_a) == 2
    assert seeds_a == seeds_b
    assert next(a.model.parameters()).device.type == 'cuda'


def test_gpu_rlsetgwo_and_bigdn_update():
    from pynetim import IMGraph
    from pynetim.algorithms import RLSetGWOAlgorithm
    from pynetim.algorithms.reinforcement_learning.deep.bigdn.agent import Agent
    from pynetim.algorithms.reinforcement_learning.deep.bigdn.models import QValueNet

    g = IMGraph([(0, 1), (1, 2), (2, 0)], directed=False)
    rl = RLSetGWOAlgorithm(
        g, pop_size=2, max_iter=1, mc_rounds=2, batch_size=2,
        device='cuda', random_seed=5,
    )
    assert rl.run(10) == {0, 1, 2}

    device = torch.device('cuda')
    agent = Agent(num_features=16, device=device, epsilon=0.0)
    loss = agent.update(
        states=[[0, 0, 0], [0, 0, 0]],
        actions=[2, 1],
        rewards=[0.1, 0.2],
        next_states=[[1, 0, 0], [0, 1, 0]],
        graphs=[g, g],
        dones=[0, 0],
    )
    assert torch.isfinite(torch.as_tensor(loss))

    q = QValueNet(16).to(device)
    assert next(q.parameters()).device.type == 'cuda'
