#pragma once

#include <limits>
#include <algorithm>
#include "base_ris_algorithm.h"

namespace pynetim {

class OPIMAlgorithm : public BaseRISAlgorithm {
protected:
    std::vector<std::vector<int>> hyperGT_vldt_;
    std::vector<std::vector<int>> hyperG_vldt_;

    int64_t numRRsets_ = 0;
    double approximation_ = 0.0;
    double influence_ = 0.0;

    void buildHyperGraphRVldt(int64_t R) {
        int prev_size = static_cast<int>(hyperGT_vldt_.size());
        if (R <= prev_size) return;

        hyperGT_vldt_.resize(R);
        hyperG_vldt_.resize(graph_->num_nodes);

        for (int i = prev_size; i < static_cast<int>(R); i++) {
            hyperGT_vldt_[i] = (model_ == "IC") ? sampleRRSetIC() : sampleRRSetLT();
            for (int node : hyperGT_vldt_[i]) {
                hyperG_vldt_[node].push_back(i);
            }
        }
    }

    double greedySelection(int k, int64_t numRRsets) {
        seedSet_.clear();
        if (numRRsets <= 0 || graph_->num_nodes <= 0) return 0.0;
        k = std::min(k, graph_->num_nodes);
        if (k <= 0) return 0.0;
        std::vector<int> coverage(graph_->num_nodes, 0);
        for (int i = 0; i < graph_->num_nodes; i++) {
            coverage[i] = static_cast<int>(hyperG_[i].size());
        }

        std::priority_queue<std::pair<int, int>> heap;
        for (int i = 0; i < graph_->num_nodes; i++) {
            if (coverage[i] > 0) {
                heap.push({coverage[i], i});
            }
        }

        std::vector<bool> edgeMark(numRRsets, false);
        seedSet_.clear();
        int64_t totalCov = 0;

        while (static_cast<int>(seedSet_.size()) < k && !heap.empty()) {
            auto [cov, node] = heap.top();
            heap.pop();

            if (cov != coverage[node]) {
                heap.push({coverage[node], node});
                continue;
            }

            totalCov += coverage[node];
            seedSet_.insert(node);
            coverage[node] = 0;

            for (int rrIdx : hyperG_[node]) {
                if (edgeMark[rrIdx]) continue;
                edgeMark[rrIdx] = true;
                for (int n : hyperGT_[rrIdx]) {
                    if (coverage[n] > 0) {
                        coverage[n]--;
                    }
                }
            }
        }

        // If fewer than k nodes have nonzero coverage (e.g. edgeless graph or isolated nodes), fill in the unselected nodes
        for (int node = 0;
             node < graph_->num_nodes && static_cast<int>(seedSet_.size()) < k;
             ++node) {
            if (seedSet_.find(node) == seedSet_.end()) {
                seedSet_.insert(node);
            }
        }

        return static_cast<double>(totalCov) * graph_->num_nodes / numRRsets;
    }

    double estimateInfluence(const std::set<int>& seeds,
                             std::vector<std::vector<int>>& hyperG,
                             int64_t numRRsets) {
        if (numRRsets <= 0) return 0.0;
        std::vector<bool> covered(numRRsets, false);
        for (int seed : seeds) {
            for (int rrIdx : hyperG[seed]) {
                covered[rrIdx] = true;
            }
        }
        int count = static_cast<int>(std::count(covered.begin(), covered.end(), true));
        return static_cast<double>(count) * graph_->num_nodes / numRRsets;
    }

    double computeLowerBound(double estimate, int64_t numSamples, double delta) {
        double error = std::sqrt(std::log(2.0 / delta) / (2.0 * numSamples));
        return estimate * (1.0 - error);
    }

    double computeUpperBound(double estimate, int64_t numSamples, double delta) {
        double error = std::sqrt(std::log(2.0 / delta) / (2.0 * numSamples));
        return estimate * (1.0 + error);
    }

public:
    OPIMAlgorithm(std::shared_ptr<Graph> graph,
                  const std::string& model,
                  std::optional<int> seed = std::nullopt,
                  bool verbose = false)
        : BaseRISAlgorithm(graph, model, seed, verbose) {}

    virtual ~OPIMAlgorithm() = default;

    std::set<int> run(int k, int64_t numRRsets, double delta = -1.0) {
        if (k <= 0 || numRRsets <= 0 || graph_->num_nodes <= 0) {
            seedSet_.clear();
            approximation_ = 0.0;
            influence_ = 0.0;
            return {};
        }
        k = std::min(k, graph_->num_nodes);
        seedSet_.clear();
        approximation_ = 0.0;
        influence_ = 0.0;

        if (delta <= 0) {
            delta = 1.0 / graph_->num_nodes;
        } else if (!(delta > 0.0 && delta < 1.0)) {
            throw std::invalid_argument("delta must be in the range (0, 1)");
        }

        int64_t trainSize = numRRsets;
        int64_t validSize = numRRsets;

        if (verbose_) {
            std::cerr << "[OPIM] Building training set: " << trainSize << " RR sets..." << std::endl;
        }
        hyperGT_.clear();
        hyperG_.clear();
        hyperG_.resize(graph_->num_nodes);
        buildHyperGraphR(trainSize);
        numRRsets_ = static_cast<int64_t>(hyperGT_.size());

        if (verbose_) {
            std::cerr << "[OPIM] Building validation set: " << validSize << " RR sets..." << std::endl;
        }
        hyperGT_vldt_.clear();
        hyperG_vldt_.clear();
        hyperG_vldt_.resize(graph_->num_nodes);
        buildHyperGraphRVldt(validSize);
        int64_t numRRsetsVldt = static_cast<int64_t>(hyperGT_vldt_.size());

        if (verbose_) {
            std::cerr << "[OPIM] Running greedy selection..." << std::endl;
        }
        double trainInf = greedySelection(k, numRRsets_);

        double validInf = estimateInfluence(seedSet_, hyperG_vldt_, numRRsetsVldt);

        double lowerBound = computeLowerBound(validInf, numRRsetsVldt, delta);
        double upperBound = computeUpperBound(trainInf, numRRsets_, delta);

        approximation_ = (upperBound > 0) ? lowerBound / upperBound : 0.0;
        influence_ = validInf;

        if (verbose_) {
            std::cerr << "[OPIM] Training set influence: " << trainInf << std::endl;
            std::cerr << "[OPIM] Validation set influence: " << validInf << std::endl;
            std::cerr << "[OPIM] Lower bound: " << lowerBound << std::endl;
            std::cerr << "[OPIM] Upper bound: " << upperBound << std::endl;
            std::cerr << "[OPIM] Approximation ratio: " << approximation_ << std::endl;
        }

        return seedSet_;
    }

    double getApproximation() const { return approximation_; }
    double getInfluence() const { return influence_; }
};

class OPIMCAlgorithm : public OPIMAlgorithm {
public:
    OPIMCAlgorithm(std::shared_ptr<Graph> graph,
                   const std::string& model,
                   std::optional<int> seed = std::nullopt,
                   bool verbose = false)
        : OPIMAlgorithm(graph, model, seed, verbose) {}

    std::set<int> run(int k, double epsilon, double delta = -1.0) {
        if (k <= 0 || graph_->num_nodes <= 0) {
            seedSet_.clear();
            approximation_ = 0.0;
            influence_ = 0.0;
            return {};
        }
        if (!(epsilon > 0.0 && epsilon < 1.0)) {
            throw std::invalid_argument("epsilon must be in the range (0, 1)");
        }
        k = std::min(k, graph_->num_nodes);
        seedSet_.clear();
        approximation_ = 0.0;
        influence_ = 0.0;

        if (delta <= 0) {
            delta = 1.0 / graph_->num_nodes;
        } else if (!(delta > 0.0 && delta < 1.0)) {
            throw std::invalid_argument("delta must be in the range (0, 1)");
        }

        const double e = std::exp(1.0);
        const double targetApprox = 1.0 - 1.0 / e - epsilon;

        double alpha = std::sqrt(std::log(6.0 / delta));
        double beta = std::sqrt((1.0 - 1.0/e) * (logCnk(graph_->num_nodes, k) + std::log(6.0 / delta)));

        int64_t numRbase = static_cast<int64_t>(std::max(1.0, 2.0 * std::pow((1.0 - 1.0/e) * alpha + beta, 2)));
        int64_t maxNumR = static_cast<int64_t>(2.0 * graph_->num_nodes *
            std::pow((1.0 - 1.0/e) * alpha + beta, 2) / k / (epsilon * epsilon)) + 1;
        if (maxNumR < numRbase) maxNumR = numRbase;

        int numIter = static_cast<int>(std::log2(static_cast<double>(maxNumR) / numRbase)) + 1;

        double iterDelta = delta / (3.0 * numIter);

        if (verbose_) {
            std::cerr << "[OPIM-C] Base RR count: " << numRbase << ", max RR count: " << maxNumR
                      << ", iterations: " << numIter << ", target approximation ratio: " << targetApprox << std::endl;
        }

        hyperGT_.clear();
        hyperG_.clear();
        hyperG_.resize(graph_->num_nodes);
        hyperGT_vldt_.clear();
        hyperG_vldt_.clear();
        hyperG_vldt_.resize(graph_->num_nodes);

        for (int idx = 0; idx < numIter; idx++) {
            int64_t numR = numRbase << idx;

            if (verbose_) {
                std::cerr << "[OPIM-C] Iteration " << (idx + 1) << "/" << numIter
                          << ": sampling " << numR << " RR sets..." << std::endl;
            }

            buildHyperGraphR(numR);
            buildHyperGraphRVldt(numR);

            numRRsets_ = static_cast<int64_t>(hyperGT_.size());
            int64_t numRRsetsVldt = static_cast<int64_t>(hyperGT_vldt_.size());

            double trainInf = greedySelection(k, numRRsets_);
            double validInf = estimateInfluence(seedSet_, hyperG_vldt_, numRRsetsVldt);

            double lowerBound = computeLowerBound(validInf, numRRsetsVldt, iterDelta);
            double upperBound = computeUpperBound(trainInf, numRRsets_, iterDelta);

            double approxOPIMC = (upperBound > 0) ? lowerBound / upperBound : 0.0;

            if (verbose_) {
                std::cerr << "[OPIM-C]   R1 size: " << numRRsets_
                          << ", R2 size: " << numRRsetsVldt
                          << ", training influence: " << trainInf
                          << ", validation influence: " << validInf
                          << ", approximation ratio: " << approxOPIMC
                          << " (target: " << targetApprox << ")" << std::endl;
            }

            if (approxOPIMC >= targetApprox) {
                approximation_ = approxOPIMC;
                influence_ = validInf;
                if (verbose_) {
                    std::cerr << "[OPIM-C] Converged! Approximation ratio: " << approximation_
                              << ", influence: " << influence_ << std::endl;
                }
                return seedSet_;
            }
        }

        approximation_ = 0.0;
        influence_ = estimateInfluence(seedSet_, hyperG_vldt_, static_cast<int64_t>(hyperGT_vldt_.size()));
        if (verbose_) {
            std::cerr << "[OPIM-C] Not converged. Final influence: " << influence_ << std::endl;
        }
        return seedSet_;
    }
};

} // namespace pynetim
