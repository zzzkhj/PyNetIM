#pragma once
#include "diffusion_model_base.h"

namespace pynetim {

class SusceptibleInfectedModel : public DiffusionModelBase {
private:
    double beta;
    int max_steps;

protected:
    int run_single_trial(
        std::mt19937& rng,
        std::uniform_real_distribution<double>& dist,
        const std::set<int>& trial_seeds,
        std::set<int>* activated_nodes = nullptr,
        std::vector<int>* activation_count = nullptr) const override {

        std::vector<char> state(num_nodes, 0);
        std::vector<int> infected;
        infected.reserve(num_nodes);

        int count = 0;

        for (int s : trial_seeds) {
            state[s] = 1;
            infected.push_back(s);
            count++;
            if (activated_nodes != nullptr) {
                activated_nodes->insert(s);
            }
            if (activation_count != nullptr) {
                (*activation_count)[s]++;
            }
        }

        // The reachable node count is used for termination when there is no step limit (infected nodes do not recover and keep trying to spread)
        std::vector<char> reachable(num_nodes, 0);
        std::vector<int> reachable_queue;
        reachable_queue.reserve(num_nodes);
        for (int s : trial_seeds) {
            if (!reachable[s]) {
                reachable[s] = 1;
                reachable_queue.push_back(s);
            }
        }
        for (size_t front = 0; front < reachable_queue.size(); ++front) {
            int u = reachable_queue[front];
            for (const auto& edge : graph->out_neighbors(u)) {
                int v = edge.to;
                if (!reachable[v]) {
                    reachable[v] = 1;
                    reachable_queue.push_back(v);
                }
            }
        }
        int reachable_count = static_cast<int>(reachable_queue.size());

        int steps = 0;
        while (count < reachable_count && (max_steps <= 0 || steps < max_steps)) {
            std::vector<int> new_infected;
            new_infected.reserve(infected.size());

            // At each time step, all infected nodes try again to infect their susceptible neighbors
            for (int u : infected) {
                const auto& neighbors = graph->out_neighbors(u);
                for (const auto& edge : neighbors) {
                    int v = edge.to;
                    if (state[v] == 0 && dist(rng) < beta) {
                        state[v] = 1;
                        new_infected.push_back(v);
                        count++;
                        if (activated_nodes != nullptr) {
                            activated_nodes->insert(v);
                        }
                        if (activation_count != nullptr) {
                            (*activation_count)[v]++;
                        }
                    }
                }
            }

            infected.insert(infected.end(), new_infected.begin(), new_infected.end());
            steps++;
        }

        return count;
    }

public:
    SusceptibleInfectedModel(
        std::shared_ptr<Graph> graph_ptr,
        const std::set<int>& seeds,
        double beta,
        int max_steps = 0,
        bool record_activated = false,
        bool record_activation_frequency = false)
        : DiffusionModelBase(graph_ptr, seeds, record_activated, record_activation_frequency),
          beta(beta), max_steps(max_steps) {

        if (beta <= 0.0 || beta > 1.0) {
            throw std::invalid_argument("beta must be in the range (0,1]");
        }
        if (max_steps < 0) {
            throw std::invalid_argument("max_steps must be a non-negative integer (0 means unlimited steps)");
        }
    }

    void set_beta(double new_beta) {
        if (new_beta <= 0.0 || new_beta > 1.0) {
            throw std::invalid_argument("beta must be in the range (0,1]");
        }
        beta = new_beta;
    }

    void set_max_steps(int steps) {
        if (steps < 0) {
            throw std::invalid_argument("max_steps must be a non-negative integer (0 means unlimited steps)");
        }
        max_steps = steps;
    }
};

}
