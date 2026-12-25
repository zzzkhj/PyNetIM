"""
Proxy Function vs MC Simulation Visualization Analysis
"""

import random
from typing import List, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from pynetim import IMGraph
from pynetim.algorithms.reinforcement_learning import CoreQAlgorithm
from pynetim.diffusion_model import IndependentCascadeModel
from pynetim.utils import generate_er_graph, generate_ba_graph, generate_ws_graph


def compute_proxy_sigma(algo: CoreQAlgorithm, seed_set: Set[int]) -> float:
    return algo._compute_sigma(seed_set)


def compute_mc_sigma(graph: IMGraph, seed_set: Set[int], mc_rounds: int = 1000) -> float:
    model = IndependentCascadeModel(graph, seed_set)
    return model.run_monte_carlo_diffusion(mc_rounds=mc_rounds)


def plot_single_node_correlation():
    """Fig1: Single node selection - Proxy vs MC scatter plot"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    networks = [
        ('ER Sparse (p=0.05)', generate_er_graph(n=100, p=0.05, random_seed=42)),
        ('ER Medium (p=0.1)', generate_er_graph(n=100, p=0.1, random_seed=42)),
        ('ER Dense (p=0.2)', generate_er_graph(n=100, p=0.2, random_seed=42)),
        ('BA Scale-free', generate_ba_graph(n=100, m=3, random_seed=42)),
        ('WS Small-world', generate_ws_graph(n=100, k=4, beta=0.3, random_seed=42)),
        ('ER Very Dense (p=0.3)', generate_er_graph(n=100, p=0.3, random_seed=42)),
    ]
    
    for idx, (name, graph) in enumerate(networks):
        ax = axes[idx // 3, idx % 3]
        
        algo = CoreQAlgorithm(graph, n_candidates=graph.num_nodes, episodes=1, random_seed=42)
        algo._k_core = algo._compute_k_core()
        
        nodes = random.sample(range(graph.num_nodes), 30)
        
        proxy_scores = []
        mc_scores = []
        
        for node in nodes:
            proxy_sigma = compute_proxy_sigma(algo, {node})
            mc_sigma = compute_mc_sigma(graph, {node}, mc_rounds=500)
            proxy_scores.append(proxy_sigma)
            mc_scores.append(mc_sigma)
        
        ax.scatter(proxy_scores, mc_scores, alpha=0.6, s=50)
        
        corr, _ = stats.spearmanr(proxy_scores, mc_scores)
        
        z = np.polyfit(proxy_scores, mc_scores, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(proxy_scores), max(proxy_scores), 100)
        ax.plot(x_line, p(x_line), 'r--', linewidth=2, label='Fit line')
        
        ax.set_xlabel('Proxy Value', fontsize=10)
        ax.set_ylabel('MC Value', fontsize=10)
        ax.set_title(f'{name}\nSpearman={corr:.3f}', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        if idx == 0:
            ax.legend()
    
    plt.suptitle('Single Node Selection: Proxy Function vs MC Simulation', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/root/PyNetIM/examples/fig1_single_node_correlation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Fig1 saved: fig1_single_node_correlation.png")


def plot_seed_size_effect():
    """Fig2: Effect of seed size on correlation"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    graph = generate_er_graph(n=100, p=0.1, random_seed=42)
    algo = CoreQAlgorithm(graph, n_candidates=graph.num_nodes, episodes=1, random_seed=42)
    algo._k_core = algo._compute_k_core()
    
    seed_sizes = [1, 2, 3, 5, 7, 10]
    
    for idx, k in enumerate(seed_sizes):
        ax = axes[idx // 3, idx % 3]
        
        proxy_scores = []
        mc_scores = []
        
        for _ in range(30):
            seed_set = set(random.sample(range(graph.num_nodes), k))
            proxy_sigma = compute_proxy_sigma(algo, seed_set)
            mc_sigma = compute_mc_sigma(graph, seed_set, mc_rounds=500)
            proxy_scores.append(proxy_sigma)
            mc_scores.append(mc_sigma)
        
        color = 'green' if k <= 3 else 'red'
        ax.scatter(proxy_scores, mc_scores, alpha=0.6, s=50, c=color)
        
        corr, _ = stats.spearmanr(proxy_scores, mc_scores)
        
        if corr > 0.5:
            z = np.polyfit(proxy_scores, mc_scores, 1)
            p = np.poly1d(z)
            x_line = np.linspace(min(proxy_scores), max(proxy_scores), 100)
            ax.plot(x_line, p(x_line), 'r--', linewidth=2)
        
        validity = "Valid" if corr > 0.5 else "Invalid"
        ax.set_xlabel('Proxy Value', fontsize=10)
        ax.set_ylabel('MC Value', fontsize=10)
        ax.set_title(f'k={k} | Spearman={corr:.3f} ({validity})', fontsize=11)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Effect of Seed Size on Ranking Correlation\n(ER Network, n=100, p=0.1)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/root/PyNetIM/examples/fig2_seed_size_effect.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Fig2 saved: fig2_seed_size_effect.png")


def plot_correlation_heatmap():
    """Fig3: Correlation heatmap under different conditions"""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    densities = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    seed_sizes = [1, 2, 3, 5, 7, 10]
    
    correlation_matrix = np.zeros((len(densities), len(seed_sizes)))
    
    for i, p in enumerate(densities):
        graph = generate_er_graph(n=100, p=p, random_seed=42)
        algo = CoreQAlgorithm(graph, n_candidates=graph.num_nodes, episodes=1, random_seed=42)
        algo._k_core = algo._compute_k_core()
        
        for j, k in enumerate(seed_sizes):
            proxy_scores = []
            mc_scores = []
            
            for _ in range(20):
                seed_set = set(random.sample(range(graph.num_nodes), k))
                proxy_sigma = compute_proxy_sigma(algo, seed_set)
                mc_sigma = compute_mc_sigma(graph, seed_set, mc_rounds=300)
                proxy_scores.append(proxy_sigma)
                mc_scores.append(mc_sigma)
            
            corr, _ = stats.spearmanr(proxy_scores, mc_scores)
            correlation_matrix[i, j] = corr
    
    im = ax.imshow(correlation_matrix, cmap='RdYlGn', aspect='auto', vmin=-0.2, vmax=1)
    
    ax.set_xticks(range(len(seed_sizes)))
    ax.set_xticklabels([f'k={k}' for k in seed_sizes])
    ax.set_yticks(range(len(densities)))
    ax.set_yticklabels([f'p={p}' for p in densities])
    
    for i in range(len(densities)):
        for j in range(len(seed_sizes)):
            value = correlation_matrix[i, j]
            color = 'white' if value < 0.5 else 'black'
            ax.text(j, i, f'{value:.2f}', ha='center', va='center', color=color, fontsize=9)
    
    ax.set_xlabel('Seed Size k', fontsize=12)
    ax.set_ylabel('Network Density p', fontsize=12)
    ax.set_title('Proxy Function Ranking Correlation Heatmap (Spearman)\nGreen=Valid, Red=Invalid', fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Spearman Correlation', fontsize=11)
    
    ax.axhline(y=4.5, color='black', linestyle='--', linewidth=2)
    ax.axvline(x=2.5, color='black', linestyle='--', linewidth=2)
    
    ax.text(5.2, 2, 'Valid Region', fontsize=12, color='darkgreen', fontweight='bold')
    ax.text(5.2, 5.5, 'Critical Region', fontsize=12, color='orange', fontweight='bold')
    ax.text(5.2, 0.5, 'Invalid Region', fontsize=12, color='darkred', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('/root/PyNetIM/examples/fig3_correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Fig3 saved: fig3_correlation_heatmap.png")


def plot_ranking_comparison():
    """Fig4: Ranking comparison"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    graph = generate_er_graph(n=100, p=0.1, random_seed=42)
    algo = CoreQAlgorithm(graph, n_candidates=graph.num_nodes, episodes=1, random_seed=42)
    algo._k_core = algo._compute_k_core()
    
    nodes = random.sample(range(graph.num_nodes), 20)
    
    results = []
    for node in nodes:
        proxy_sigma = compute_proxy_sigma(algo, {node})
        mc_sigma = compute_mc_sigma(graph, {node}, mc_rounds=1000)
        results.append((node, proxy_sigma, mc_sigma))
    
    results_by_proxy = sorted(results, key=lambda x: x[1], reverse=True)
    results_by_mc = sorted(results, key=lambda x: x[2], reverse=True)
    
    ax1 = axes[0]
    proxy_ranks = list(range(1, len(results_by_proxy) + 1))
    mc_ranks_for_proxy = []
    mc_ranking = {x[0]: i+1 for i, x in enumerate(results_by_mc)}
    
    for node, _, _ in results_by_proxy:
        mc_ranks_for_proxy.append(mc_ranking[node])
    
    colors = ['green' if abs(p - m) <= 3 else 'red' for p, m in zip(proxy_ranks, mc_ranks_for_proxy)]
    ax1.scatter(proxy_ranks, mc_ranks_for_proxy, c=colors, s=80, alpha=0.7)
    ax1.plot([1, 20], [1, 20], 'k--', linewidth=2, label='Perfect match')
    ax1.set_xlabel('Proxy Ranking', fontsize=12)
    ax1.set_ylabel('MC Ranking', fontsize=12)
    ax1.set_title('Ranking Comparison: Proxy vs MC\nGreen=diff<=3, Red=diff>3', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    
    ax2 = axes[1]
    nodes_sorted = [x[0] for x in results_by_proxy]
    proxy_values = [x[1] for x in results_by_proxy]
    mc_values = [x[2] for x in results_by_proxy]
    
    x = np.arange(len(nodes_sorted))
    width = 0.35
    
    ax2_twin = ax2.twinx()
    
    bars1 = ax2.bar(x - width/2, proxy_values, width, label='Proxy Value', color='steelblue', alpha=0.7)
    bars2 = ax2_twin.bar(x + width/2, mc_values, width, label='MC Value', color='coral', alpha=0.7)
    
    ax2.set_xlabel('Node (sorted by proxy ranking)', fontsize=12)
    ax2.set_ylabel('Proxy Value', fontsize=12, color='steelblue')
    ax2_twin.set_ylabel('MC Value', fontsize=12, color='coral')
    ax2.set_xticks(x)
    ax2.set_xticklabels(nodes_sorted, rotation=45, ha='right')
    ax2.set_title('Node Influence Value Comparison', fontsize=12)
    
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    plt.savefig('/root/PyNetIM/examples/fig4_ranking_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Fig4 saved: fig4_ranking_comparison.png")


def plot_algorithm_comparison():
    """Fig5: Algorithm comparison"""
    from pynetim.algorithms.reinforcement_learning import TCQAlgorithm
    from pynetim.algorithms.population import SADPEAAlgorithm
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    graph = generate_er_graph(n=100, p=0.1, random_seed=42)
    k_values = [3, 5, 7, 10]
    
    algorithms = {
        'CoreQ (RL)': lambda g, k: CoreQAlgorithm(g, n_candidates=30, episodes=100, random_seed=42).run(k=k),
        'TCQ (RL)': lambda g, k: TCQAlgorithm(g, n_candidates=30, episodes=100, random_seed=42).run(k=k),
        'SADPEA (EA)': lambda g, k: SADPEAAlgorithm(g, pop_size=20, max_iter=30, random_seed=42).run(k=k),
        'Random': lambda g, k: set(random.sample(range(g.num_nodes), k)),
    }
    
    results = {name: [] for name in algorithms}
    
    for k in k_values:
        for name, algo_func in algorithms.items():
            seeds = algo_func(graph, k)
            mc_sigma = compute_mc_sigma(graph, seeds, mc_rounds=500)
            results[name].append(mc_sigma)
    
    x = np.arange(len(k_values))
    width = 0.2
    
    for i, (name, values) in enumerate(results.items()):
        ax.bar(x + i * width, values, width, label=name, alpha=0.8)
    
    ax.set_xlabel('Seed Size k', fontsize=12)
    ax.set_ylabel('MC Influence', fontsize=12)
    ax.set_title('Algorithm Comparison (ER Network, n=100, p=0.1)', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([f'k={k}' for k in k_values])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('/root/PyNetIM/examples/fig5_algorithm_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Fig5 saved: fig5_algorithm_comparison.png")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    
    print("Generating visualization figures...")
    print("=" * 50)
    
    plot_single_node_correlation()
    plot_seed_size_effect()
    plot_correlation_heatmap()
    plot_ranking_comparison()
    plot_algorithm_comparison()
    
    print("=" * 50)
    print("All figures generated!")
    print("\nFigure descriptions:")
    print("  fig1: Single node selection - Proxy vs MC scatter plot")
    print("  fig2: Effect of seed size on correlation")
    print("  fig3: Correlation heatmap under different conditions")
    print("  fig4: Ranking comparison")
    print("  fig5: Algorithm comparison")
