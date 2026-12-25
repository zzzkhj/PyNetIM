# PyNetIM

[中文](README.md) | [English](README.en.md)

[![GitHub stars](https://img.shields.io/github/stars/zzzkhj/PyNetIM?color=blue&style=flat&logo=github)](https://github.com/zzzkhj/PyNetIM)
[![PyPI version](https://badge.fury.io/py/pynetim.svg)](https://pypi.org/project/pynetim/)
[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://zzzkhj.github.io/PyNetIM/)

[PyNetIM](https://zzzkhj.github.io/PyNetIM/) is a Python library for the **Influence Maximization (IM) problem** on social networks. It integrates classic algorithms, diffusion models, and a high-performance C++ backend, and is suitable for algorithm research, performance comparison, and scientific experiments.

## Key Features

- **Diffusion models**: Independent Cascade (IC), Linear Threshold (LT), SI, SIR, and custom models
- **Influence maximization algorithms**: heuristic, simulation-based, RIS-based, deep learning, deep reinforcement learning, and population optimization
- **Deep learning algorithms**: SIMBA, HIM, HyRES, IMInfector, GATSH
- **Deep reinforcement learning algorithms**: ToupleGDD, S2V-DQN, BiGDN, BiGDNS, CoreQ, TCQ
- **High-performance C++ backend**: 20-30x faster than pure Python for core computations
- **Evaluation tools**: ranking, influence, seed quality, and network metrics, plus algorithm timing and multi-run statistics
- **Visualization**: graph structure, seed nodes, node values, and diffusion results (matplotlib)
- **Weight management**: automatic download and local caching of pretrained weights

## Installation

```bash
pip install pynetim
```

Optional dependencies:

```bash
pip install pynetim[deep-learning]  # Deep learning: torch, torch-geometric
pip install pynetim[rl]             # Deep RL: also includes torch-scatter
pip install pynetim[embedding]      # Embeddings: torch, gensim
pip install pynetim[evaluation]     # Ranking correlation evaluation: scipy
pip install pynetim[visualization]  # Visualization: matplotlib
pip install pynetim[test]           # Test dependencies: pytest, etc.
pip install pynetim[all]            # All optional dependencies
```

Python 3.8+ is required; building from source requires a C++17 compiler. See the [installation guide](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/installation.html) for details.

## Quick Start

```python
from pynetim import IMGraph, IndependentCascadeModel, IMMAlgorithm

# 1. Create a graph
edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
graph = IMGraph(edges, weights=0.3)

# 2. Select seed nodes
imm = IMMAlgorithm(graph, model='IC', epsilon=0.5)
seeds = imm.run(k=2)
print(f"Seed nodes: {seeds}")

# 3. Evaluate average influence
model = IndependentCascadeModel(graph, set(seeds))
avg_influence = model.run_monte_carlo_diffusion(
    1000, use_multithread=True, num_threads=4
)
print(f"Average influence: {avg_influence:.2f}")
```

## Algorithm Quick Reference

### Diffusion Models

| Model | Class | Typical Use |
| --- | --- | --- |
| Independent Cascade (IC) | `IndependentCascadeModel` | Social network propagation |
| Linear Threshold (LT) | `LinearThresholdModel` | Opinion and innovation diffusion |
| SI | `SusceptibleInfectedModel` | Epidemic spread |
| SIR | `SusceptibleInfectedRecoveredModel` | Epidemic spread with recovery |
| Custom model | Subclass or callback interface | Custom diffusion rules |

### Influence Maximization Algorithms

| Category | Algorithms | Typical Use |
| --- | --- | --- |
| Heuristic | Degree, DegreeDiscount, PageRank, VoteRank, KShell, Betweenness, Closeness, EigenVector, SingleDiscount | Fast baselines |
| Simulation-based | Greedy, CELF, CELF++ | High accuracy on small/medium graphs |
| RIS-based | IMM, TIM, TIM+, OPIM-C | Large graphs with approximation guarantees |
| Deep learning | SIMBA, HIM, HyRES, IMInfector, GATSH | Learned influence estimation and seed selection |
| Deep reinforcement learning | ToupleGDD, S2V-DQN, BiGDN, BiGDNS, CoreQ, TCQ | GNN + reinforcement learning |
| Population optimization | RLSetGWO, SADPEA | Metaheuristic search |
| Baseline | Random | Random baseline |

> The table uses short algorithm names. See the [API reference](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/api/algorithms.html) and [usage guide](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/usage.html) for full class names, arguments, and examples.

## Visualization

```python
from pynetim import IMGraph, IndependentCascadeModel, plot_graph, plot_diffusion

graph = IMGraph([(0, 1, 0.5), (1, 2, 0.5), (2, 0, 0.5), (0, 3, 0.4)], directed=False)
seeds = {0}

# Highlight seeds (use node_values for degree/activation-frequency coloring)
plot_graph(graph, seeds=seeds, labels=True, title="Seeds", save_path="seeds.png")

# Highlight seeds, activated nodes, and inactive nodes
model = IndependentCascadeModel(
    graph, seeds, record_activated=True, record_activation_frequency=True
)
model.run_single_simulation(random_seed=42)
plot_diffusion(
    graph,
    seeds,
    model.get_activated_nodes(),
    frequencies=model.get_activation_frequency(),
    save_path="diffusion.png",
)
```

Install the visualization dependency with `pip install pynetim[visualization]`.

| Seed Highlighting | Node Values | Diffusion Result |
| --- | --- | --- |
| ![Seed highlighting](https://raw.githubusercontent.com/zzzkhj/PyNetIM/main/assets/visualization/01_graph_seeds.png) | ![Node values](https://raw.githubusercontent.com/zzzkhj/PyNetIM/main/assets/visualization/02_graph_node_values.png) | ![Diffusion result](https://raw.githubusercontent.com/zzzkhj/PyNetIM/main/assets/visualization/03_diffusion.png) |

See the [visualization API](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/api/visualization.html) for more details.

## Documentation

| Content | Chinese | English |
| --- | --- | --- |
| Home | [Chinese Docs](https://zzzkhj.github.io/PyNetIM/v1.0.0/) | [English Docs](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/) |
| Quickstart | [Quickstart](https://zzzkhj.github.io/PyNetIM/v1.0.0/quickstart.html) | [Quick Start](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/quickstart.html) |
| Usage Guide | [Usage Guide](https://zzzkhj.github.io/PyNetIM/v1.0.0/usage.html) | [Usage Guide](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/usage.html) |
| API Reference | [API Docs](https://zzzkhj.github.io/PyNetIM/v1.0.0/api/graph.html) | [API Reference](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/api/graph.html) |
| Benchmarks | [Benchmarks](https://zzzkhj.github.io/PyNetIM/v1.0.0/benchmark.html) | [Benchmarks](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/benchmark.html) |
| Changelog | [CHANGELOG](CHANGELOG.md) | [CHANGELOG.en](CHANGELOG.en.md) |

## Testing and Contributing

```bash
python -m pytest tests/ -q
```

For contribution guidelines and coding conventions, see [CONTRIBUTING.en.md](CONTRIBUTING.en.md) ([中文](CONTRIBUTING.md)).

## License and Acknowledgments

This project is released under the MIT License. See [LICENSE](LICENSE) for details. Thanks to TraeAI, GLM, and DeepSeek for assistance with development, debugging, and documentation.
