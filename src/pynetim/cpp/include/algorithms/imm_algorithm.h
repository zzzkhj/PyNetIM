#pragma once

#include "base_ris_algorithm.h"

namespace pynetim {

class IMMAlgorithm : public BaseRISAlgorithm {
private:
    double epsilon_;
    int    l_;

    double step1(int k) {
        if (verbose_) {
            std::cerr << "[IMM] Phase 1: estimating lower bound of OPT..." << std::endl;
        }
        double eps_p = epsilon_ * std::sqrt(2.0);

        int64_t prev_ci = 0;
        for (int x = 1; x <= 64; x++) {
            double ci_value = (2.0 + 2.0/3.0 * eps_p) *
                (l_ * std::log(static_cast<double>(graph_->num_nodes))
                 + logCnk(graph_->num_nodes, k)
                 + std::log(2.0)) *
                std::pow(2.0, x) / (eps_p * eps_p);
            int64_t ci = static_cast<int64_t>(std::max(1.0, ci_value));
            if (ci <= prev_ci) ci = prev_ci + 1;

            if (verbose_) {
                std::cerr << "[IMM]   Iteration " << x
                          << ": sampling " << (ci - prev_ci)
                          << " additional RR sets (total: " << ci << ")..." << std::endl;
            }
            buildHyperGraphR(ci);
            prev_ci = ci;

            double ept = buildSeedSet(k);
            if (ept > 1.0 / std::pow(2.0, x)) {
                double OPT_prime = ept * graph_->num_nodes;
                if (verbose_) {
                    std::cerr << "[IMM]   Found OPT' = " << OPT_prime
                              << " (ept=" << ept << ")" << std::endl;
                }
                return OPT_prime;
            }
        }
        return static_cast<double>(graph_->num_nodes);
    }

    void step2(int k, double OPT_prime) {
        if (verbose_) {
            std::cerr << "[IMM] Phase 2: final sampling and selection..." << std::endl;
        }
        const double e = std::exp(1.0);

        double alpha = std::sqrt(l_ * std::log(graph_->num_nodes) + std::log(2.0));
        double beta  = std::sqrt((1.0 - 1.0/e) *
                                 (logCnk(graph_->num_nodes, k)
                                  + l_ * std::log(graph_->num_nodes)
                                  + std::log(2.0)));

        if (OPT_prime <= 0.0 || !std::isfinite(OPT_prime)) {
            OPT_prime = static_cast<double>(std::max(1, graph_->num_nodes));
        }
        double R_value = 2.0 * graph_->num_nodes *
            std::pow((1.0 - 1.0/e) * alpha + beta, 2) /
            (OPT_prime * epsilon_ * epsilon_);
        int64_t R = static_cast<int64_t>(std::max(1.0, R_value));

        if (verbose_) {
            std::cerr << "[IMM]   Sampling " << R << " RR sets..." << std::endl;
        }
        buildHyperGraphR(R);
        buildSeedSet(k);
        if (verbose_) {
            std::cerr << "[IMM]   Total RR sets: "
                      << hyperGT_.size() << std::endl;
        }
    }

public:
    IMMAlgorithm(std::shared_ptr<Graph> graph, const std::string& model,
                 double epsilon = 0.5, int l = 1,
                 std::optional<int> seed = std::nullopt,
                 bool verbose = false)
        : BaseRISAlgorithm(graph, model, seed, verbose), epsilon_(epsilon), l_(l) {
        if (epsilon_ <= 0 || epsilon_ >= 1)
            throw std::invalid_argument("epsilon must be in the range (0, 1)");
    }

    std::set<int> run(int k) {
        if (k <= 0 || graph_->num_nodes <= 0) return {};
        k = std::min(k, graph_->num_nodes);
        hyperGT_.clear();
        hyperG_.clear();
        hyperG_.resize(graph_->num_nodes);
        seedSet_.clear();
        if (graph_->num_nodes == 1) {
            seedSet_.insert(0);
            return seedSet_;
        }
        double OPT_prime = step1(k);
        step2(k, OPT_prime);
        return seedSet_;
    }
};

} // namespace pynetim
