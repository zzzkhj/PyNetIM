#pragma once

#include "base_ris_algorithm.h"

namespace pynetim {

class TIMAlgorithm : public BaseRISAlgorithm {
private:
    double epsilon_;
    int    l_;

    double estimateOPT(int k) {
        if (verbose_) {
            std::cerr << "[TIM] Phase 1: estimating OPT..." << std::endl;
        }
        double eps_p = epsilon_ / (1.0 + epsilon_);

        double R_value = (2.0 + 2.0/3.0 * eps_p) *
            (l_ * std::log(static_cast<double>(graph_->num_nodes))
             + logCnk(graph_->num_nodes, k)
             + std::log(2.0)) /
            (eps_p * eps_p);
        int64_t R = static_cast<int64_t>(std::max(1.0, R_value));

        if (verbose_) {
            std::cerr << "[TIM]   Sampling " << R << " RR sets..." << std::endl;
        }
        buildHyperGraphR(R);
        double ept = buildSeedSet(k);
        double OPT = ept * graph_->num_nodes;
        if (verbose_) {
            std::cerr << "[TIM]   Estimated OPT = " << OPT
                      << " (ept=" << ept << ")" << std::endl;
        }
        return OPT;
    }

public:
    TIMAlgorithm(std::shared_ptr<Graph> graph, const std::string& model,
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

        double OPT_prime = estimateOPT(k);
        if (OPT_prime <= 0.0 || !std::isfinite(OPT_prime)) {
            OPT_prime = static_cast<double>(graph_->num_nodes);
        }

        if (verbose_) {
            std::cerr << "[TIM] Phase 2: final sampling and selection..." << std::endl;
        }
        double R_value = (2.0 + 2.0/3.0 * epsilon_) *
            graph_->num_nodes *
            (l_ * std::log(static_cast<double>(graph_->num_nodes))
             + logCnk(graph_->num_nodes, k)
             + std::log(2.0)) /
            (OPT_prime * epsilon_ * epsilon_);
        int64_t R = static_cast<int64_t>(std::max(1.0, R_value));

        if (verbose_) {
            std::cerr << "[TIM]   Sampling " << R << " RR sets..." << std::endl;
        }
        buildHyperGraphR(R);
        buildSeedSet(k);
        if (verbose_) {
            std::cerr << "[TIM]   Total RR sets: "
                      << hyperGT_.size() << std::endl;
        }
        return seedSet_;
    }
};

class TIMPlusAlgorithm : public BaseRISAlgorithm {
private:
    double epsilon_;
    int    l_;

    double estimateOPTPlus(int k) {
        if (verbose_) {
            std::cerr << "[TIM+] Phase 1: adaptively estimating OPT..." << std::endl;
        }
        double eps_p = epsilon_ * std::sqrt(2.0);

        int max_iter = static_cast<int>(std::floor(std::log2(static_cast<double>(std::max(2, graph_->num_nodes)))));
        int64_t prev_ci = 0;

        for (int x = 1; x <= std::max(1, max_iter); x++) {
            double log2n = std::log2(static_cast<double>(std::max(2, graph_->num_nodes)));
            double ci_value = (6.0 * l_ * std::log(static_cast<double>(graph_->num_nodes))
                 + 6.0 * std::log(log2n)) *
                std::pow(2.0, x) / (eps_p * eps_p);
            int64_t ci = static_cast<int64_t>(std::max(1.0, ci_value));
            if (ci <= prev_ci) ci = prev_ci + 1;

            if (verbose_) {
                std::cerr << "[TIM+]   Iteration " << x
                          << ": sampling " << (ci - prev_ci)
                          << " additional RR sets (total: " << ci << ")..." << std::endl;
            }
            buildHyperGraphR(ci);
            prev_ci = ci;

            double ept = buildSeedSet(k);
            if (ept > 1.0 / std::pow(2.0, x)) {
                double OPT = ept * graph_->num_nodes;
                if (verbose_) {
                    std::cerr << "[TIM+]   Found OPT = " << OPT
                              << " (ept=" << ept << ")" << std::endl;
                }
                return OPT;
            }
        }

        if (verbose_) {
            std::cerr << "[TIM+]   Using fallback OPT = n" << std::endl;
        }
        return static_cast<double>(graph_->num_nodes);
    }

public:
    TIMPlusAlgorithm(std::shared_ptr<Graph> graph, const std::string& model,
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

        double OPT_prime = estimateOPTPlus(k);
        if (OPT_prime <= 0.0 || !std::isfinite(OPT_prime)) {
            OPT_prime = static_cast<double>(graph_->num_nodes);
        }

        if (verbose_) {
            std::cerr << "[TIM+] Phase 2: final sampling and selection..." << std::endl;
        }
        double R_value = (2.0 + 2.0/3.0 * epsilon_) *
            graph_->num_nodes *
            (l_ * std::log(static_cast<double>(graph_->num_nodes))
             + logCnk(graph_->num_nodes, k)
             + std::log(2.0)) /
            (OPT_prime * epsilon_ * epsilon_);
        int64_t R = static_cast<int64_t>(std::max(1.0, R_value));

        if (verbose_) {
            std::cerr << "[TIM+]   Sampling " << R << " RR sets..." << std::endl;
        }
        buildHyperGraphR(R);
        buildSeedSet(k);
        if (verbose_) {
            std::cerr << "[TIM+]   Total RR sets: "
                      << hyperGT_.size() << std::endl;
        }
        return seedSet_;
    }
};

} // namespace pynetim
