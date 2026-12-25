# PyNetIM

[中文](README.md) | [English](README.en.md)

[![GitHub stars](https://img.shields.io/github/stars/zzzkhj/PyNetIM?color=blue&style=flat&logo=github)](https://github.com/zzzkhj/PyNetIM)
[![PyPI version](https://badge.fury.io/py/pynetim.svg)](https://pypi.org/project/pynetim/)
[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://zzzkhj.github.io/PyNetIM/)

[PyNetIM](https://zzzkhj.github.io/PyNetIM/) 是一个用于**社交网络影响力最大化（Influence Maximization, IM）**的 Python 库，集成了多种经典算法、扩散模型和高性能 C++ 后端，适用于算法研究、性能对比与科研实验。

## 核心特性

- **传播模型**：独立级联（IC）、线性阈值（LT）、SI、SIR，支持自定义传播模型
- **影响力最大化算法**：启发式、模拟类、RIS 类、深度学习、深度强化学习与种群优化
- **深度学习算法**：SIMBA、HIM、HyRES、IMInfector、GATSH
- **深度强化学习算法**：ToupleGDD、S2V-DQN、BiGDN、BiGDNS、CoreQ、TCQ
- **高性能 C++ 后端**：核心计算比纯 Python 快 20–30 倍
- **评估与实验工具**：排名、影响力、种子质量、网络指标，算法计时与多次运行统计
- **可视化**：网络结构、种子节点、节点数值与扩散过程高亮（matplotlib）
- **权重管理**：预训练权重自动下载与本地缓存

## 安装

```bash
pip install pynetim
```

可选依赖：

```bash
pip install pynetim[deep-learning]  # 深度学习：torch、torch-geometric
pip install pynetim[rl]             # 深度强化学习：额外包含 torch-scatter
pip install pynetim[embedding]      # 图嵌入：torch、gensim
pip install pynetim[evaluation]     # 排序相关性评估：scipy
pip install pynetim[visualization]  # 可视化：matplotlib
pip install pynetim[test]           # 测试依赖：pytest 等
pip install pynetim[all]            # 全部可选依赖
```

要求 Python 3.8+；从源码编译安装需要 C++17 编译器。更多说明见[安装文档](https://zzzkhj.github.io/PyNetIM/v1.0.0/installation.html)。

## 快速开始

```python
from pynetim import IMGraph, IndependentCascadeModel, IMMAlgorithm

# 1. 创建图
edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
graph = IMGraph(edges, weights=0.3)

# 2. 选择种子节点
imm = IMMAlgorithm(graph, model='IC', epsilon=0.5)
seeds = imm.run(k=2)
print(f"种子节点: {seeds}")

# 3. 评估平均影响力
model = IndependentCascadeModel(graph, set(seeds))
avg_influence = model.run_monte_carlo_diffusion(
    1000, use_multithread=True, num_threads=4
)
print(f"平均影响力: {avg_influence:.2f}")
```

## 常用算法速查

### 扩散模型

| 模型 | 类名 | 适用场景 |
| --- | --- | --- |
| 独立级联（IC） | `IndependentCascadeModel` | 社交网络传播 |
| 线性阈值（LT） | `LinearThresholdModel` | 观点与创新传播 |
| SI | `SusceptibleInfectedModel` | 疫情传播 |
| SIR | `SusceptibleInfectedRecoveredModel` | 含恢复过程的传播 |
| 自定义模型 | 继承或回调接口 | 自定义传播规则 |

### 影响力最大化算法

| 类型 | 算法 | 适用场景 |
| --- | --- | --- |
| 启发式 | Degree、DegreeDiscount、PageRank、VoteRank、KShell、Betweenness、Closeness、EigenVector、SingleDiscount | 速度优先、快速基线 |
| 模拟类 | Greedy、CELF、CELF++ | 高精度、小中规模图 |
| RIS 类 | IMM、TIM、TIM+、OPIM-C | 大规模图、近似保证 |
| 深度学习 | SIMBA、HIM、HyRES、IMInfector、GATSH | 学习式影响力估计与种子选择 |
| 深度强化学习 | ToupleGDD、S2V-DQN、BiGDN、BiGDNS、CoreQ、TCQ | 图神经网络 + 强化学习 |
| 种群优化 | RLSetGWO、SADPEA | 元启发式搜索 |
| 基准 | Random | 随机基线 |

> 表中为算法简称；完整类名、参数和示例见 [API 参考](https://zzzkhj.github.io/PyNetIM/v1.0.0/api/algorithms.html) 与[详细使用指南](https://zzzkhj.github.io/PyNetIM/v1.0.0/usage.html)。

## 可视化

```python
from pynetim import IMGraph, IndependentCascadeModel, plot_graph, plot_diffusion

graph = IMGraph([(0, 1, 0.5), (1, 2, 0.5), (2, 0, 0.5), (0, 3, 0.4)], directed=False)
seeds = {0}

# 高亮种子节点（可用 node_values 按度/激活频率等数值着色）
plot_graph(graph, seeds=seeds, labels=True, title="Seeds", save_path="seeds.png")

# 高亮种子、已激活与未激活节点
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

安装可视化依赖：`pip install pynetim[visualization]`。

| 种子节点高亮 | 节点数值着色 | 扩散结果 |
| --- | --- | --- |
| ![种子节点高亮](https://raw.githubusercontent.com/zzzkhj/PyNetIM/main/assets/visualization/01_graph_seeds.png) | ![节点数值着色](https://raw.githubusercontent.com/zzzkhj/PyNetIM/main/assets/visualization/02_graph_node_values.png) | ![扩散结果](https://raw.githubusercontent.com/zzzkhj/PyNetIM/main/assets/visualization/03_diffusion.png) |

更多说明见[可视化 API](https://zzzkhj.github.io/PyNetIM/v1.0.0/api/visualization.html)。

## 文档

| 内容 | 中文 | English |
| --- | --- | --- |
| 文档首页 | [中文文档](https://zzzkhj.github.io/PyNetIM/v1.0.0/) | [English Docs](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/) |
| 快速开始 | [Quickstart](https://zzzkhj.github.io/PyNetIM/v1.0.0/quickstart.html) | [Quick Start](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/quickstart.html) |
| 详细使用指南 | [使用指南](https://zzzkhj.github.io/PyNetIM/v1.0.0/usage.html) | [Usage Guide](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/usage.html) |
| API 参考 | [API 文档](https://zzzkhj.github.io/PyNetIM/v1.0.0/api/graph.html) | [API Reference](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/api/graph.html) |
| 性能与算法对比 | [性能基准](https://zzzkhj.github.io/PyNetIM/v1.0.0/benchmark.html) | [Benchmarks](https://zzzkhj.github.io/PyNetIM/v1.0.0/en/benchmark.html) |
| 更新日志 | [CHANGELOG](CHANGELOG.md) | [CHANGELOG.en](CHANGELOG.en.md) |

## 测试与贡献

```bash
python -m pytest tests/ -q
```

贡献流程与代码规范请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)（[English](CONTRIBUTING.en.md)）。

## 许可证与致谢

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE)。感谢 TraeAI、GLM、DeepSeek 在开发、调试和文档编写中提供的辅助。
