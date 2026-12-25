#pragma once
#include <vector>
#include <tuple>
#include <unordered_set>
#include <unordered_map>
#include <stdexcept>
#include <string>
#include <sstream>
#include <memory>
#include <algorithm>
#include "../utils.h"

namespace pynetim {

struct EdgeHash {
    size_t operator()(const std::pair<int, int>& p) const noexcept {
        return (static_cast<size_t>(p.first) << 32)
            ^ static_cast<size_t>(p.second);
    }
};

struct Edge {
    int to;
    double weight;

    Edge(int t, double w) : to(t), weight(w) {}
};

class Graph {
public:
    int num_nodes;
    int num_edges;
    bool directed;
    std::unordered_map<std::pair<int, int>, double, EdgeHash> edges;
    std::unordered_map<int, int> original_to_internal;
    std::vector<int> internal_to_original;

private:
    std::vector<std::vector<Edge>> adj;
    std::vector<std::vector<Edge>> rev_adj;

    std::vector<int> out_degree_cache;
    std::vector<int> in_degree_cache;
    bool degrees_dirty;

    void update_degree_cache() {
        if (!degrees_dirty) return;

        out_degree_cache.resize(num_nodes);
        in_degree_cache.resize(num_nodes);

        for (int u = 0; u < num_nodes; ++u) {
            out_degree_cache[u] = static_cast<int>(adj[u].size());
            in_degree_cache[u] = static_cast<int>(rev_adj[u].size());
        }

        degrees_dirty = false;
    }

    void validate_node(int u) const {
        if (u < 0 || u >= num_nodes) {
            std::ostringstream oss;
            oss << "Node " << u << " is out of range [0, " << num_nodes << ")";
            throw std::out_of_range(oss.str());
        }
    }

    void set_adj_weight(int u, int v, double w) {
        for (auto& edge : adj[u]) {
            if (edge.to == v) {
                edge.weight = w;
                return;
            }
        }
    }

    void set_rev_adj_weight(int dst, int src, double w) {
        for (auto& edge : rev_adj[dst]) {
            if (edge.to == src) {
                edge.weight = w;
                return;
            }
        }
    }

    void init_graph(
        const std::vector<std::tuple<int, int>>& edges_list,
        const std::vector<double>& weights,
        bool renumber,
        int num_nodes_hint) {

        if (!weights.empty() && weights.size() != edges_list.size()) {
            std::ostringstream oss;
            oss << "edges and weights length mismatch: "
                << edges_list.size() << " edges vs " << weights.size() << " weights";
            throw std::invalid_argument(oss.str());
        }
        if (num_nodes_hint < -1) {
            throw std::invalid_argument("num_nodes must be non-negative");
        }

        std::vector<std::tuple<int, int>> processed_edges;

        if (renumber) {
            auto [processed, o2i, i2o] = utils::renumber_edges_full(edges_list);
            processed_edges = processed;
            original_to_internal = o2i;
            internal_to_original = i2o;
            int base_nodes = static_cast<int>(internal_to_original.size());
            if (num_nodes_hint >= 0) {
                if (num_nodes_hint < base_nodes) {
                    std::ostringstream oss;
                    oss << "num_nodes (" << num_nodes_hint
                        << ") is smaller than the number of nodes in edges ("
                        << base_nodes << ")";
                    throw std::invalid_argument(oss.str());
                }
                for (int i = base_nodes; i < num_nodes_hint; ++i) {
                    original_to_internal[i] = i;
                    internal_to_original.push_back(i);
                }
            }
            num_nodes = static_cast<int>(internal_to_original.size());
        } else {
            int max_node = -1;
            for (const auto& e : edges_list) {
                int u = std::get<0>(e);
                int v = std::get<1>(e);
                if (u < 0 || v < 0) {
                    throw std::invalid_argument("node ids must be non-negative when renumber=False");
                }
                max_node = std::max(max_node, u);
                max_node = std::max(max_node, v);
            }
            if (num_nodes_hint >= 0) {
                if (max_node >= num_nodes_hint) {
                    std::ostringstream oss;
                    oss << "num_nodes (" << num_nodes_hint
                        << ") must be greater than the maximum node id ("
                        << max_node << ")";
                    throw std::invalid_argument(oss.str());
                }
                num_nodes = num_nodes_hint;
            } else {
                num_nodes = max_node + 1;
            }
            processed_edges = edges_list;
            internal_to_original.resize(num_nodes);
            for (int i = 0; i < num_nodes; ++i) {
                original_to_internal[i] = i;
                internal_to_original[i] = i;
            }
        }

        adj.resize(num_nodes);
        rev_adj.resize(num_nodes);
        out_degree_cache.resize(num_nodes, 0);
        in_degree_cache.resize(num_nodes, 0);

        if (!processed_edges.empty()) {
            edges.reserve(directed ? processed_edges.size()
                                   : processed_edges.size() * 2);
            std::vector<int> out_counts(num_nodes, 0);
            std::vector<int> in_counts(num_nodes, 0);
            for (const auto& e : processed_edges) {
                int u = std::get<0>(e);
                int v = std::get<1>(e);
                out_counts[u]++;
                in_counts[v]++;
                if (!directed && u != v) {
                    out_counts[v]++;
                    in_counts[u]++;
                }
            }
            for (int i = 0; i < num_nodes; ++i) {
                adj[i].reserve(out_counts[i]);
                rev_adj[i].reserve(in_counts[i]);
            }
        }

        for (size_t i = 0; i < processed_edges.size(); ++i) {
            int u = std::get<0>(processed_edges[i]);
            int v = std::get<1>(processed_edges[i]);
            double w = weights.empty() ? 1.0 : weights[i];
            add_edge(u, v, w);
        }
    }

public:
    Graph(const std::vector<std::tuple<int, int>>& edges_list,
        const std::vector<double>& weights = {},
        bool directed = true,
        bool renumber = false,
        int num_nodes_hint = -1)
        : num_nodes(0), num_edges(0), directed(directed), degrees_dirty(true) {
        init_graph(edges_list, weights, renumber, num_nodes_hint);
    }

    Graph(const std::vector<std::tuple<int, int>>& edges_list,
        double uniform_weight,
        bool directed = true,
        bool renumber = false,
        int num_nodes_hint = -1)
        : num_nodes(0), num_edges(0), directed(directed), degrees_dirty(true) {
        std::vector<double> weights(edges_list.size(), uniform_weight);
        init_graph(edges_list, weights, renumber, num_nodes_hint);
    }

    Graph(const Graph& other) = delete;
    Graph& operator=(const Graph& other) = delete;

    Graph(Graph&& other) noexcept
        : num_nodes(other.num_nodes),
          num_edges(other.num_edges),
          directed(other.directed),
          edges(std::move(other.edges)),
          original_to_internal(std::move(other.original_to_internal)),
          internal_to_original(std::move(other.internal_to_original)),
          adj(std::move(other.adj)),
          rev_adj(std::move(other.rev_adj)),
          out_degree_cache(std::move(other.out_degree_cache)),
          in_degree_cache(std::move(other.in_degree_cache)),
          degrees_dirty(other.degrees_dirty) {
        other.num_nodes = 0;
        other.num_edges = 0;
    }

    Graph& operator=(Graph&& other) noexcept {
        if (this != &other) {
            num_nodes = other.num_nodes;
            num_edges = other.num_edges;
            directed = other.directed;
            adj = std::move(other.adj);
            rev_adj = std::move(other.rev_adj);
            edges = std::move(other.edges);
            original_to_internal = std::move(other.original_to_internal);
            internal_to_original = std::move(other.internal_to_original);
            out_degree_cache = std::move(other.out_degree_cache);
            in_degree_cache = std::move(other.in_degree_cache);
            degrees_dirty = other.degrees_dirty;

            other.num_nodes = 0;
            other.num_edges = 0;
        }
        return *this;
    }

    void add_edge(int u, int v, double w = 1.0) {
        validate_node(u);
        validate_node(v);

        if (edges.find({ u, v }) != edges.end()) {
            edges[{u, v}] = w;
            set_adj_weight(u, v, w);
            set_rev_adj_weight(v, u, w);
            if (!directed) {
                edges[{v, u}] = w;
                set_adj_weight(v, u, w);
                if (u != v) {
                    set_rev_adj_weight(u, v, w);
                }
            }
            return;
        }

        adj[u].emplace_back(v, w);
        edges.emplace(std::make_pair(u, v), w);
        num_edges++;

        if (directed) {
            rev_adj[v].emplace_back(u, w);
        }
        else {
            if (u != v) {
                adj[v].emplace_back(u, w);
                edges.emplace(std::make_pair(v, u), w);
                rev_adj[u].emplace_back(v, w);
            }
            rev_adj[v].emplace_back(u, w);
        }

        degrees_dirty = true;
    }

    void add_edges(const std::vector<std::tuple<int, int>>& edges_list,
        const std::vector<double>& weights = {}) {
        if (!weights.empty() && edges_list.size() != weights.size()) {
            throw std::runtime_error("edges and weights length mismatch");
        }

        for (size_t i = 0; i < edges_list.size(); ++i) {
            int u = std::get<0>(edges_list[i]);
            int v = std::get<1>(edges_list[i]);
            double w = weights.empty() ? 1.0 : weights[i];
            add_edge(u, v, w);
        }
    }

    void update_edge_weight(int u, int v, double w) {
        validate_node(u);
        validate_node(v);
        auto it = edges.find({ u, v });
        if (it == edges.end()) {
            std::ostringstream oss;
            oss << "Edge (" << u << ", " << v << ") does not exist";
            throw std::runtime_error(oss.str());
        }
        edges[{u, v}] = w;
        set_adj_weight(u, v, w);
        set_rev_adj_weight(v, u, w);
        if (!directed) {
            edges[{v, u}] = w;
            set_adj_weight(v, u, w);
            if (u != v) {
                set_rev_adj_weight(u, v, w);
            }
        }
    }

    void remove_edge(int u, int v) {
        validate_node(u);
        validate_node(v);
        auto it = edges.find({ u, v });
        if (it == edges.end()) {
            std::ostringstream oss;
            oss << "Edge (" << u << ", " << v << ") does not exist";
            throw std::runtime_error(oss.str());
        }

        auto& neighbors = adj[u];
        neighbors.erase(
            std::remove_if(neighbors.begin(), neighbors.end(),
                [v](const Edge& e) { return e.to == v; }),
            neighbors.end());

        if (directed) {
            auto& rev_neighbors = rev_adj[v];
            rev_neighbors.erase(
                std::remove_if(rev_neighbors.begin(), rev_neighbors.end(),
                    [u](const Edge& e) { return e.to == u; }),
                rev_neighbors.end());
        }
        else {
            auto& rev_adj_neighbors = rev_adj[v];
            rev_adj_neighbors.erase(
                std::remove_if(rev_adj_neighbors.begin(), rev_adj_neighbors.end(),
                    [u](const Edge& e) { return e.to == u; }),
                rev_adj_neighbors.end());
            if (u != v) {
                auto& rev_adj_u = rev_adj[u];
                rev_adj_u.erase(
                    std::remove_if(rev_adj_u.begin(), rev_adj_u.end(),
                        [v](const Edge& e) { return e.to == v; }),
                    rev_adj_u.end());
                auto& neighbors_v = adj[v];
                neighbors_v.erase(
                    std::remove_if(neighbors_v.begin(), neighbors_v.end(),
                        [u](const Edge& e) { return e.to == u; }),
                    neighbors_v.end());
                edges.erase({ v, u });
            }
        }

        edges.erase(it);
        num_edges--;
        degrees_dirty = true;
    }

    void remove_edges(const std::vector<std::tuple<int, int>>& edges_list) {
        for (const auto& e : edges_list) {
            int u = std::get<0>(e);
            int v = std::get<1>(e);
            remove_edge(u, v);
        }
    }

    const std::vector<Edge>& out_neighbors(int u) const {
        validate_node(u);
        return adj[u];
    }

    std::vector<int> out_neighbors_list(int u) const {
        validate_node(u);
        std::vector<int> neighbors;
        neighbors.reserve(adj[u].size());
        for (const auto& edge : adj[u]) {
            neighbors.push_back(edge.to);
        }
        return neighbors;
    }

    std::vector<std::tuple<int, double>> out_neighbors_fast(int u) const {
        validate_node(u);
        std::vector<std::tuple<int, double>> result;
        result.reserve(adj[u].size());
        for (const auto& edge : adj[u]) {
            result.emplace_back(edge.to, edge.weight);
        }
        return result;
    }

    std::pair<std::vector<int>, std::vector<double>> out_neighbors_arrays(int u) const {
        validate_node(u);
        std::vector<int> targets;
        std::vector<double> weights;
        targets.reserve(adj[u].size());
        weights.reserve(adj[u].size());
        for (const auto& edge : adj[u]) {
            targets.push_back(edge.to);
            weights.push_back(edge.weight);
        }
        return {targets, weights};
    }

    std::vector<int> in_neighbors(int u) const {
        validate_node(u);
        std::vector<int> neighbors;
        neighbors.reserve(rev_adj[u].size());
        for (const auto& edge : rev_adj[u]) {
            neighbors.push_back(edge.to);
        }
        return neighbors;
    }

    const std::vector<Edge>& in_edges(int u) const {
        validate_node(u);
        return rev_adj[u];
    }

    int out_degree(int u) const {
        validate_node(u);
        return static_cast<int>(adj[u].size());
    }

    int in_degree(int u) const {
        validate_node(u);
        return static_cast<int>(rev_adj[u].size());
    }

    int degree(int u) const {
        return directed ? in_degree(u) + out_degree(u) : out_degree(u);
    }

    std::vector<int> get_all_degrees() const {
        std::vector<int> degree_vector(num_nodes, 0);
        for (int u = 0; u < num_nodes; u++) {
            degree_vector[u] = degree(u);
        }
        return degree_vector;
    }

    std::vector<int> get_all_in_degrees() const {
        std::vector<int> degree_vector(num_nodes, 0);
        for (int u = 0; u < num_nodes; u++) {
            degree_vector[u] = in_degree(u);
        }
        return degree_vector;
    }

    std::vector<int> get_all_out_degrees() const {
        std::vector<int> degree_vector(num_nodes, 0);
        for (int u = 0; u < num_nodes; u++) {
            degree_vector[u] = out_degree(u);
        }
        return degree_vector;
    }

    std::vector<int> batch_out_degree(const std::vector<int>& nodes) const {
        std::vector<int> degrees;
        degrees.reserve(nodes.size());
        for (int u : nodes) {
            degrees.push_back(out_degree(u));
        }
        return degrees;
    }

    std::vector<int> batch_in_degree(const std::vector<int>& nodes) const {
        std::vector<int> degrees;
        degrees.reserve(nodes.size());
        for (int u : nodes) {
            degrees.push_back(in_degree(u));
        }
        return degrees;
    }

    std::vector<int> batch_degree(const std::vector<int>& nodes) const {
        std::vector<int> degrees;
        degrees.reserve(nodes.size());
        for (int u : nodes) {
            degrees.push_back(degree(u));
        }
        return degrees;
    }

    std::vector<std::vector<int>> batch_out_neighbors(const std::vector<int>& nodes) const {
        std::vector<std::vector<int>> result;
        result.reserve(nodes.size());
        for (int u : nodes) {
            validate_node(u);
            std::vector<int> neighbors;
            neighbors.reserve(adj[u].size());
            for (const auto& edge : adj[u]) {
                neighbors.push_back(edge.to);
            }
            result.push_back(std::move(neighbors));
        }
        return result;
    }

    std::vector<std::vector<std::tuple<int, double>>> batch_out_neighbors_with_weights(const std::vector<int>& nodes) const {
        std::vector<std::vector<std::tuple<int, double>>> result;
        result.reserve(nodes.size());
        for (int u : nodes) {
            validate_node(u);
            std::vector<std::tuple<int, double>> neighbors;
            neighbors.reserve(adj[u].size());
            for (const auto& edge : adj[u]) {
                neighbors.emplace_back(edge.to, edge.weight);
            }
            result.push_back(std::move(neighbors));
        }
        return result;
    }

    std::vector<double> batch_get_edge_weight(const std::vector<std::tuple<int, int>>& edge_list, double default_value = 0.0, bool raise_on_missing = false) const {
        std::vector<double> weights;
        weights.reserve(edge_list.size());
        for (const auto& e : edge_list) {
            int u = std::get<0>(e);
            int v = std::get<1>(e);
            auto it = edges.find({ u, v });
            if (it == edges.end()) {
                if (raise_on_missing) {
                    std::ostringstream oss;
                    oss << "Edge (" << u << ", " << v << ") does not exist";
                    throw std::runtime_error(oss.str());
                }
                weights.push_back(default_value);
            } else {
                weights.push_back(it->second);
            }
        }
        return weights;
    }

    const std::vector<std::vector<Edge>>& get_adj_list() const {
        return adj;
    }

    std::vector<std::vector<std::tuple<int, double>>> get_adj_list_py() const {
        std::vector<std::vector<std::tuple<int, double>>> result;
        result.reserve(num_nodes);
        for (int u = 0; u < num_nodes; ++u) {
            std::vector<std::tuple<int, double>> neighbors;
            neighbors.reserve(adj[u].size());
            for (const auto& edge : adj[u]) {
                neighbors.emplace_back(edge.to, edge.weight);
            }
            result.push_back(std::move(neighbors));
        }
        return result;
    }

    std::vector<std::vector<double>> get_adj_matrix() const {
        std::vector<std::vector<double>> adj_matrix(
            num_nodes, std::vector<double>(num_nodes, 0.0));

        for (int u = 0; u < num_nodes; ++u) {
            for (const auto& edge : adj[u]) {
                adj_matrix[u][edge.to] = edge.weight;
            }
        }
        return adj_matrix;
    }

    std::vector<std::tuple<int, int, double>> get_adj_matrix_sparse() const {
        std::vector<std::tuple<int, int, double>> sparse_matrix;
        sparse_matrix.reserve(num_edges);

        for (int u = 0; u < num_nodes; ++u) {
            for (const auto& edge : adj[u]) {
                sparse_matrix.emplace_back(u, edge.to, edge.weight);
            }
        }
        return sparse_matrix;
    }

    double get_edge_weight(int u, int v) const {
        validate_node(u);
        validate_node(v);
        auto it = edges.find({ u, v });
        if (it == edges.end()) {
            std::ostringstream oss;
            oss << "Edge (" << u << ", " << v << ") does not exist";
            throw std::runtime_error(oss.str());
        }
        return it->second;
    }

    bool has_edge(int u, int v) const {
        validate_node(u);
        validate_node(v);
        return edges.find({ u, v }) != edges.end();
    }

    std::string __repr__() const {
        std::ostringstream oss;
        oss << (directed ? "Directed" : "Undirected")
            << " graph with " << num_nodes << " nodes and " << num_edges << " edges";
        return oss.str();
    }
};

}
