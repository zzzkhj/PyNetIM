# 更新日志 (Changelog)

[中文](CHANGELOG.md) | [English](CHANGELOG.en.md)

本文档记录 PyNetIM 项目的所有重要变更。

格式基于 [Keep a Changelog](https://keepachangelog.com/)。

***

## 版本历史

| 版本                            | 发布日期       | 主要更新                           |
| ----------------------------- | ---------- | ------------------------------ |
| [v1.0.0](changelog/v1.0.0.md) | 2026-12-25 | 首个稳定版本：新增 SIMBA / HIM / HyRES 算法、移除旧版 Python 实现、Windows MSVC 修复与全面 Bug 修复 |
| [v0.5.5](changelog/v0.5.5.md) | 2026-05-01 | 图嵌入模块、GATSH算法、全局随机种子控制、启发式模块重构、文档风格统一 |
| [v0.5.4](changelog/v0.5.4.md) | 2026-04-28 | 图分解函数、随机图生成、CoreQ/TCQ算法、种群优化算法 |
| [v0.5.3](changelog/v0.5.3.md) | 2026-04-16 | 跨平台编译修复、C++17 兼容性、深度学习模块重构     |
| [v0.5.2](changelog/v0.5.2.md) | 2026-04-16 | 深度学习算法模块、训练框架、pybind 签名文档修复    |
| [v0.5.1](changelog/v0.5.1.md) | 2026-04-10 | 评估指标模块、时间测量工具、7个启发式算法          |
| [v0.5.0](changelog/v0.5.0.md) | 2026-04-07 | 模块扁平化、算法模块、自定义传播模型、OPIM算法、中文输出 |
| [v0.4.5](changelog/v0.4.5.md) | 2026-04-04 | SI/SIR 扩散模型、统一权重支持             |
| [v0.4.4](changelog/v0.4.4.md) | 2026-03-30 | 激活频率记录、随机种子改进                  |
| [v0.4.3](changelog/v0.4.3.md) | 2026-03-30 | 激活节点记录功能                       |
| [v0.4.2](changelog/v0.4.2.md) | 2026-03-24 | 线程安全修复                         |
| [v0.4.1](changelog/v0.4.1.md) | 2026-03-24 | 性能优化                           |
| [v0.4.0](changelog/v0.4.0.md) | 2026-03-23 | C++ 图支持、学术参考文献                 |
| [v0.3.0](changelog/v0.3.0.md) | 2025-XX-XX | 初始版本发布                         |

***

## 最新版本

### \[v1.0.0] - 2026-12-25

**新增功能**:

- 首个稳定版本
- 新增 `SIMBAAlgorithm`：轻量 GraphSAGE 代理模型 + 批量多交换模拟退火，支持 `IC`/`LT`；训练样本由 PyNetIM 自身扩散模型生成，不依赖 `ndlib`；支持权重保存/加载与 CPU/GPU
- 新增 `HIMAlgorithm`：Lorentz 双曲空间影响力表示学习 + 自适应滑窗种子选择（`ASW`）/ 双曲原点距离排序（`HBO`）；支持 `IC`/`LT`、有向/无向图、权重保存/加载与可复现随机种子
- 新增 `HyRESAlgorithm`：超球面表示均衡偏移 + 线性响应影响力估计与邻接重叠贪心选择；支持 `GAT`/`GCN`/`SAGE`/`Transformer`/`GIN`、`full`/`fast` 推理、默认结构特征或自定义 `node_features`、权重保存/加载与可复现随机种子
- 依赖分组优化：`deep-learning` 聚焦 `torch` + `torch-geometric`；新增 `rl` 可选组（额外包含深度强化学习所需的 `torch-scatter`）；新增 `test` 测试依赖组（`pytest`、`igraph`、`scipy`、`matplotlib`、`gensim`）
- 新增可视化模块 `pynetim.visualization`：提供 `plot_graph`（种子节点高亮、节点数值着色、颜色条、布局/标签/保存与已有 `ax` 支持）与 `plot_diffusion`（种子/已激活/未激活节点分类着色、可选激活频率缩放与图例）；新增 `visualization` 可选依赖组（`matplotlib`）

**Bug 修复**:

- 修复 Windows 平台 MSVC 编译失败问题
  - 在 `setup.py` 的 Windows 编译参数中添加 `/utf-8`
  - 解决源码为 UTF-8 时，中文 Windows（默认代码页 936）下 MSVC 按 GBK 解析导致的中文字符串编译错误（`warning C4819`、`error C2001`）
  - 影响：`pip install pynetim` 在 Windows 上从源码构建 wheel 失败
- C++ 核心修复：`Graph.h` 无向图 `in_neighbors`/权重更新/孤立节点/三元组边/越界检查、图转换保留节点与 `weight_attr`
- 扩散模型修复：统一 IC/LT/SI/SIR 标准传播语义（LT 单次扩散固定阈值并跨步累积、每次模拟重新采样；SI 所有感染者每步重试并按可达集终止；SIR 先传播后恢复且新感染者本步不恢复）、`max_steps`、激活记录重置与单/多线程一致、负数种子/越界种子校验、全局种子与多进程图保持
- RIS 修复：`k > n` 截断终止、`logCnk`/单节点保护、OPIMC `epsilon` 校验与状态清理
- Python 算法修复：Greedy/CELF/CELF++、VoteRank、Single/DegreeDiscount、PageRank 权重与悬挂节点、Closeness 公式、GATSH 设备与随机种子、CoreQ/TCQ 入邻居与局部 RNG、IMInfector 排序与空图、SADPEA 死循环/n=1/恰好 k、RLSetGWO DQN 损失与 `k > n`
- 深度强化学习修复：`device='auto'` CPU 报错、模块级全局种子副作用、S2V 原地修改与无向图边特征形状、多图 batch action 偏移、IMEnvironment 奖励时机、GraphEnvironment RR、StudentAgent Double DQN、NodeEncoder `convs2`、BiGDN 选择与返回类型、ToupleGDD 初始嵌入改为论文 PDW 局部/全局影响上下文（RWR + r-hop 出邻居采样）与 `no_grad` 训练
- 嵌入与评估修复：随机种子可复现且局部化、`most_similar` 排除自身、Struc2Vec `stay_prob=0`、Inf2Vec alpha/目标嵌入/概率归一化、评估指标边界与有向距离、WeightManager 原子下载与 MD5
- 移除旧版 Python 实现子模块 `src/pynetim/py`（C++ 重构后不再维护），相关功能统一使用 C++ 后端实现
- 发布前稳定性验收：修复启发式/模拟/人口/RL/RIS 算法的负 `k`、`seeds` 残留、空图与边界校验问题；修复随机图无边图丢节点与全局随机源污染；完善评估/嵌入/工具函数校验；`OPIM`/`OPIMC` 零覆盖率补齐种子；`SI` 绑定默认参数与类型存根对齐；移除 `-mavx2` 并补充可选依赖组；统一 Google 风格文档注释与类型存根；修复无向自环图邻居重复与删除崩溃、`BiGDNSAlgorithm(pretrained=False)` 离线下载、`GATSH` 超参校验与 `Inf2Vec` 索引校验

👉 [查看完整更新内容](changelog/v1.0.0.md)

### \[v0.5.5] - 2026-05-01

**新增模块**:

- 图嵌入模块 (`pynetim.embedding`)
  - Node2Vec: 有偏随机游走图嵌入算法 (KDD 2016)
  - DeepWalk: 均匀随机游走图嵌入算法 (KDD 2014)
  - 支持 gensim 和 pytorch 两种训练后端
- 全局随机种子控制 (`pynetim.random`)
  - 同时控制 Python random、NumPy、PyTorch 和 C++ 模块
  - 类似 `numpy.random.seed()` 的使用方式
  - 确保实验可复现

**新增算法**:

- GATSHAlgorithm: 基于图注意力网络和结构洞的启发式算法 (ICETIS 2024)

**模块重构**:

- 启发式算法模块按类型分类:
  - `centrality.py`: 中心性算法 (Degree, PageRank, K-shell, Betweenness, Closeness, Eigenvector)
  - `discount.py`: 折扣算法 (SingleDiscount, DegreeDiscount)
  - `vote.py`: 投票算法 (VoteRank)
  - `gatsh.py`: GNN相关算法 (GATSH)

**文档改进**:

- 统一所有文档注释为 Google 风格
- 参数注释格式统一（移除括号类型标注）
- 返回值、示例、参考文献格式统一
- 移除 NumPy 风格分割线
- 补充缺失的 Attributes 部分

**新增功能**:

- 全局随机种子控制
  - `pynetim.random.seed()`: 设置 C++ 模块全局种子
  - `pynetim.random.clear_seed()`: 清除全局种子
  - `pynetim.random.get_random_seed()`: 获取当前种子
  - `pynetim.random.has_seed()`: 检查是否已设置
  - 仅控制 C++ 扩散模型和 RIS 算法，不干预 Python 随机状态
- 双向图转换工具函数
  - `from_networkx()`: networkx → IMGraph
  - `from_igraph()`: igraph → IMGraph
  - `from_scipy_sparse()`: scipy 稀疏矩阵 → IMGraph
  - `from_pyg()`: PyTorch Geometric → IMGraph

**改进**:

- 移除 generators.py 中重复的 import 语句
- 图生成函数返回时设置 `renumber=False`
- 修复 utils/__init__.py 中 generate_* 函数的导入路径问题
- 移除 RL 模块中硬编码的随机种子
- **随机种子控制精简**: `pynetim.random` 仅控制 C++ 模块，不再干预 Python 随机状态
- **种子集保留顺序**: 新增 `get_seeds_ordered()` 方法，`self.seeds` 改为有序列表
- **ToupleGDD 修复**: 修复 `_init_state()` 设备不一致问题
- **ToupleGDD / S2V-DQN 性能优化**: 缓存图结构，迭代推理时避免重复重建 edge_index/edge_weight/edge_attr

👉 [查看完整更新内容](changelog/v0.5.5.md)

### \[v0.5.4] - 2026-04-28

**新增功能**:

- 权重管理器模块 (`pynetim.weights.WeightManager`)
  - 从远程 URL 自动下载预训练权重
  - 本地缓存机制（`~/.pynetim/weights/`）
  - 下载进度条显示（使用 tqdm）
- 图分解函数 (`pynetim.graph.compute_k_shell_values`)
  - K-shell 分解，Batagelj-Zaversnik 算法，O(m) 时间复杂度
- 随机图生成函数 (`pynetim.utils`)
  - generate\_er\_graph: Erdős-Rényi 随机图
  - generate\_ba\_graph: Barabási-Albert 无标度网络
  - generate\_ws\_graph: Watts-Strogatz 小世界网络
- 强化学习算法模块 (`pynetim.algorithms.reinforcement_learning`)
  - BaseRLAlgorithm: 传统强化学习算法基类
  - CoreQAlgorithm: K-core 层次引导的 Q-learning 算法 (Expert Systems With Applications, 2025)
  - TCQAlgorithm: K-core 引导的目标约束 Q-learning 算法 (Neurocomputing, 2025)
  - deep/: 深度强化学习子模块（BiGDN, ToupleGDD）
- 种群优化算法模块 (`pynetim.algorithms.population`)
  - BasePopulationAlgorithm: 种群优化算法基类
  - RLSetGWOAlgorithm: 基于强化学习的灰狼优化算法
  - SADPEAAlgorithm: 结构感知双概率进化自适应算法 (Information Sciences, 2025)

**目录重组**:

- 深度强化学习算法从 `deep_learning/` 迁移到 `reinforcement_learning/deep/`
- `deep_learning/` 保留给纯深度学习算法（非 RL）

**改进**:

- BiGDN 和 ToupleGDD 算法集成权重管理器
- BaseDLAlgorithm 添加 diffusion\_model 参数支持
- BaseDRLAlgorithm 参数传递统一（明确接收 diffusion\_model 和 mc\_rounds）
- WeightManager 添加完整类型提示
- 参数命名统一（k, max\_iter, random\_seed）
- 传播模型新增 `normalize` 参数，支持归一化影响力结果（除以图规模）

**Bug 修复**:

- 修复 ToupleGDD 算法节点嵌入维度不匹配导致的运行时错误

**新增导出**:

- `WeightManager` (pynetim.weights)
- `compute_k_shell_values` (pynetim.graph)
- `generate_er_graph`, `generate_ba_graph`, `generate_ws_graph` (pynetim.utils)
- `CoreQAlgorithm`, `TCQAlgorithm`, `BaseRLAlgorithm`, `BaseDRLAlgorithm` (pynetim.algorithms)
- `RLSetGWOAlgorithm`, `SADPEAAlgorithm`, `BasePopulationAlgorithm` (pynetim.algorithms)

👉 [查看完整更新内容](changelog/v0.5.4.md)

### \[v0.5.3] - 2026-04-16

**Bug 修复**:

- 修复 GitHub Actions 中 Linux/macOS 平台的构建失败问题
- 修复 macOS ARM64 编译失败（移除不兼容的 -mavx2 编译选项）
- 移除 C++20 `<format>` 依赖，改用 C++17 兼容的 `std::ostringstream`
- 修复 utils 模块参数签名显示问题（禁用 pybind 自动签名，手动定义类型提示）

**改进**:

- C++ 标准要求从 C++20 降至 C++17
- 编译器要求降低：GCC 8+, Clang 7+, MSVC 19.14+
- 平台特定编译选项自动选择
- 深度学习模块代码重构：
  - 新增 DRL 算法基类: BaseDRLAlgorithm, BiGDNBaseAlgorithm
  - 移除算法类冗余 train() 方法，训练功能统一由 Trainer 类提供
  - 移除算法类中的训练参数（gamma, epsilon, lr, target\_update, n\_steps, ntype 等）
  - 移除算法类中的 save\_weights() 方法（推理阶段不需要）
  - Trainer 内部方法私有化（select\_action → \_select\_action 等）
  - 统一 device 参数默认值为 'auto'
  - 重构 Trainer 参数，将配置参数从 train() 移到 __init__
  - 统一 n\_steps 参数命名（ToupleGDD 模块 n\_step → n\_steps）

**文档更新**:

- 修正 BiGDNS 使用说明（推理时不需要 teacher\_path）
- 添加预训练权重说明
- 更新系统要求

👉 [查看完整更新内容](changelog/v0.5.3.md)

### \[v0.5.2] - 2026-04-16

**新增功能**:

- 深度学习影响力最大化算法模块 (`pynetim.algorithms.deep_learning`)
  - ToupleGDD: 三重门控图神经网络 + DQN (IEEE TCSS 2024)
  - S2V-DQN: Structure2Vec + DQN (NeurIPS 2017)
  - BiGDN: 端到端图神经网络 + DQN (Expert Syst. Appl. 2025)
  - BiGDNS: BiGDN 学生模型，支持知识蒸馏
- 训练框架: ToupleGDDTrainer, S2VDQNTrainer, BiGDNTrainer, BiGDNNodeEncoderTrainer
- 支持 topk 一次性选择和迭代选择两种推理模式
- 预训练权重自动加载

**Bug 修复**:

- 修复 pybind 算法绑定文件签名文档重复问题（IMM/TIM/OPIM/BaseRIS）
- 修复 opim\_algorithm.pyi 中 `run()` 方法多余的 `mode` 参数
- 添加 SI/SIR 模型缺失的 `set_beta()`, `set_max_steps()`, `set_gamma()` 方法绑定
- 添加 graph.pyi 缺失的 `get_adj_list_py()` 方法

**改进**:

- 所有 pybind 绑定添加友好的中文错误提示

👉 [查看完整更新内容](changelog/v0.5.2.md)

### \[v0.5.1] - 2026-04-10

**新增功能**:

- 评估指标模块 (evaluation)：排名指标、影响力指标、种子质量指标、网络指标
- 时间测量模块 (timing)：装饰器、AlgorithmTimer、多次运行统计
- 工具函数 (utils)：最短路径计算（支持跳数和权重）
- 7个经典启发式算法：DegreeCentrality, PageRank, VoteRank, K-shell, Betweenness, Closeness, Eigenvector

**API 变更**:

- 参数重命名：`rounds` → `mc_rounds`，`seed` → `random_seed`
- 所有 `random_seed` 默认值改为 `None`（每次结果不同）
- 多线程参数验证：`use_multithread=True` 时 `num_threads` 必须 > 0

👉 [查看完整更新内容](changelog/v0.5.1.md)

### \[v0.5.0] - 2026-04-07

**重大变更**:

- 模块结构扁平化，C++ 模块直接作为主模块
- `pynetim.py` 模块进入维护模式
- `out_neighbors()` 返回类型变更

**新增功能**:

- 影响力最大化算法模块 (`pynetim.algorithms`)
  - 启发式: SingleDiscount, DegreeDiscount
  - 模拟类: Greedy, CELF, CELF++
  - RIS类: BaseRIS, IMM, TIM, TIM+
  - OPIM类: OPIM, OPIM-C (SIGMOD 2018)
- 自定义传播模型支持 (`BaseCallbackDiffusionModel`, `BaseMultiprocessDiffusionModel`)
- 类型提示改进，`help()` 显示清晰类型
- 所有输出信息本地化为中文

👉 [查看完整更新内容](changelog/v0.5.0.md)

***

## 版本说明

### 版本号规范

PyNetIM 遵循 [语义化版本控制](https://semver.org/) (Semantic Versioning)：

- **主版本号 (MAJOR)**: 不兼容的 API 修改
- **次版本号 (MINOR)**: 向下兼容的功能性新增
- **修订号 (PATCH)**: 向下兼容的问题修正

### 版本类型

- **主版本更新**: 重大架构变更、API 不兼容
- **次版本更新**: 新增功能、性能优化
- **修订版本更新**: Bug 修复、文档更新

***

## 更新分类

### 🎯 功能新增

- 新的算法实现
- 新的传播模型
- 新的图操作功能

### ⚡ 性能优化

- 算法效率提升
- 内存使用优化
- 计算速度提升

### 🐛 Bug 修复

- 代码错误修复
- 边界情况处理
- 兼容性问题修复

### 📚 文档改进

- API 文档更新
- 示例代码更新
- 学术参考文献添加

### 🔧 内部改进

- 代码重构
- 测试覆盖提升
- 构建流程优化

***

## 贡献指南

如果您想为 PyNetIM 做出贡献，请：

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

***

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。

***

## 联系方式

- **作者**: Zhang Kaijing
- **项目主页**: <https://zzzkhj.github.io/PyNetIM/>
- **问题反馈**: [GitHub Issues](https://github.com/zzzkhj/PyNetIM/issues)

***

**最后更新**: 2026-06-28
