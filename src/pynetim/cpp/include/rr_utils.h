#pragma once

#include <vector>
#include <queue>
#include <random>
#include <memory>
#include <cstdint>
#include <algorithm>
#include <optional>
#include <string>
#include "graph/Graph.h"

namespace pynetim {
namespace utils {

struct RRWorkspace {
    std::vector<uint32_t> visited;
    uint32_t epoch = 0;
    std::vector<int> queue;

    uint32_t next_epoch(int num_nodes) {
        if (static_cast<int>(visited.size()) < num_nodes) {
            visited.resize(num_nodes, 0);
        }
        ++epoch;
        if (epoch == 0) {
            std::fill(visited.begin(), visited.end(), 0);
            epoch = 1;
        }
        return epoch;
    }
};

inline std::vector<int> sampleRRSetICImpl(
    const std::shared_ptr<Graph>& graph,
    std::mt19937& rng,
    RRWorkspace& ws) {
    std::vector<int> rr_set;
    const int n = graph->num_nodes;
    if (n <= 0) return rr_set;

    const uint32_t mark = ws.next_epoch(n);
    std::uniform_int_distribution<int> start_dist(0, n - 1);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    auto& q = ws.queue;
    q.clear();

    int start = start_dist(rng);
    rr_set.push_back(start);
    ws.visited[start] = mark;
    q.push_back(start);

    size_t front = 0;
    while (front < q.size()) {
        int u = q[front++];
        for (const auto& edge : graph->in_edges(u)) {
            int v = edge.to;
            if (ws.visited[v] == mark) continue;
            if (dist(rng) <= edge.weight) {
                ws.visited[v] = mark;
                rr_set.push_back(v);
                q.push_back(v);
            }
        }
    }
    return rr_set;
}

inline std::vector<int> sampleRRSetIC(
    std::shared_ptr<Graph> graph,
    std::mt19937& rng) {
    thread_local RRWorkspace ws;
    return sampleRRSetICImpl(graph, rng, ws);
}

inline std::vector<int> sampleRRSetLTImpl(
    const std::shared_ptr<Graph>& graph,
    std::mt19937& rng,
    RRWorkspace& ws) {
    std::vector<int> rr_set;
    const int n = graph->num_nodes;
    if (n <= 0) return rr_set;

    const uint32_t mark = ws.next_epoch(n);
    std::uniform_int_distribution<int> start_dist(0, n - 1);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    int current = start_dist(rng);
    rr_set.push_back(current);
    ws.visited[current] = mark;

    while (true) {
        const auto& in_edges = graph->in_edges(current);
        if (in_edges.empty()) break;

        double r = dist(rng);
        double cum = 0.0;
        int selected = -1;
        for (const auto& edge : in_edges) {
            cum += edge.weight;
            if (r <= cum) {
                selected = edge.to;
                break;
            }
        }
        if (selected == -1 || ws.visited[selected] == mark) break;
        ws.visited[selected] = mark;
        rr_set.push_back(selected);
        current = selected;
    }
    return rr_set;
}

inline std::vector<int> sampleRRSetLT(
    std::shared_ptr<Graph> graph,
    std::mt19937& rng) {
    thread_local RRWorkspace ws;
    return sampleRRSetLTImpl(graph, rng, ws);
}

inline std::vector<std::vector<int>> generateRRSets(
    std::shared_ptr<Graph> graph,
    int num_sets,
    const std::string& model,
    std::optional<int> seed = std::nullopt
) {
    std::mt19937 rng;
    if (seed.has_value()) {
        rng.seed(seed.value());
    } else {
        std::random_device rd;
        rng.seed(rd());
    }

    std::vector<std::vector<int>> rr_sets;
    if (num_sets <= 0) return rr_sets;
    rr_sets.reserve(num_sets);

    RRWorkspace ws;
    if (model == "IC") {
        for (int i = 0; i < num_sets; i++) {
            rr_sets.push_back(sampleRRSetICImpl(graph, rng, ws));
        }
    } else {
        for (int i = 0; i < num_sets; i++) {
            rr_sets.push_back(sampleRRSetLTImpl(graph, rng, ws));
        }
    }
    return rr_sets;
}

}
}
