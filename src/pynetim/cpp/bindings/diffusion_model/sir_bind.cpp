#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "diffusion_model/susceptible_infected_recovered.h"

namespace py = pybind11;

#include "resolve_seed.h"

namespace {

using pynetim_bind::resolve_random_seed;

}

PYBIND11_MODULE(susceptible_infected_recovered_model, m) {
    m.doc() = "SIR model (Susceptible-Infected-Recovered) for simulating epidemic spreading";

    {
        py::options options;
        options.disable_function_signatures();

        py::class_<pynetim::SusceptibleInfectedRecoveredModel>(m, "SusceptibleInfectedRecoveredModel")
            .def(py::init([](py::object graph_obj, const std::set<int>& seeds, double beta, double gamma, bool record_activated, bool record_activation_frequency) {
                try {
                    auto graph_ptr = py::cast<std::shared_ptr<pynetim::Graph>>(graph_obj);
                    return std::make_unique<pynetim::SusceptibleInfectedRecoveredModel>(graph_ptr, seeds, beta, gamma, record_activated, record_activation_frequency);
                } catch (const py::cast_error&) {
                    throw py::type_error("SusceptibleInfectedRecoveredModel() invalid argument: graph must be of type IMGraph.\nUsage: SusceptibleInfectedRecoveredModel(graph, seeds, beta, gamma, record_activated=False, record_activation_frequency=False)");
                }
            }),
                py::arg("graph"), py::arg("seeds"), py::arg("beta"), py::arg("gamma"), py::arg("record_activated") = false, py::arg("record_activation_frequency") = false,
                py::keep_alive<0, 1>(),
                R"doc(__init__(graph: IMGraph, seeds: set[int], beta: float, gamma: float, record_activated: bool = False, record_activation_frequency: bool = False) -> None

Construct the SIR model.

Args:
    graph: Graph object.
    seeds: Initial infected node set.
    beta: Infection probability, must be in the range (0, 1].
    gamma: Recovery probability, must be in the range (0, 1].
    record_activated: Whether to record infected/recovered nodes, defaults to False.
    record_activation_frequency: Whether to record infection/recovery frequency, defaults to False.
)doc")

            .def("set_seeds", &pynetim::SusceptibleInfectedRecoveredModel::set_seeds,
                py::arg("new_seeds"),
                R"doc(set_seeds(new_seeds: set[int]) -> None

Update the seed node set.

Args:
    new_seeds: New seed node set.
)doc")

            .def("set_beta", &pynetim::SusceptibleInfectedRecoveredModel::set_beta,
                py::arg("beta"),
                R"doc(set_beta(beta: float) -> None

Set the infection probability.

Args:
    beta: Infection probability, must be in the range (0, 1].
)doc")

            .def("set_gamma", &pynetim::SusceptibleInfectedRecoveredModel::set_gamma,
                py::arg("gamma"),
                R"doc(set_gamma(gamma: float) -> None

Set the recovery probability.

Args:
    gamma: Recovery probability, must be in the range (0, 1].
)doc")

            .def("set_record_activated", &pynetim::SusceptibleInfectedRecoveredModel::set_record_activated,
                py::arg("record"),
                R"doc(set_record_activated(record: bool) -> None

Enable or disable recording of infected/recovered nodes.

Args:
    record: Whether to record infected/recovered nodes.
)doc")

            .def("set_record_activation_frequency", &pynetim::SusceptibleInfectedRecoveredModel::set_record_activation_frequency,
                py::arg("record"),
                R"doc(set_record_activation_frequency(record: bool) -> None

Enable or disable recording of infection/recovery frequency.

Args:
    record: Whether to record infection/recovery frequency.
)doc")

            .def("run_single_simulation",
                [](pynetim::SusceptibleInfectedRecoveredModel& self, py::object random_seed_obj) {
                    auto [use_random_seed, random_seed] = resolve_random_seed(random_seed_obj);
                    return self.run_single_simulation(use_random_seed, random_seed);
                },
                py::arg("random_seed") = py::none(),
                R"doc(run_single_simulation(random_seed: int | None = None) -> int

Run a single diffusion simulation.

Args:
    random_seed: Random seed for reproducible results. If None, uses the global seed (if set) or a true random seed.

Returns:
    int: Number of nodes infected in this simulation.
)doc")

            .def("get_activated_nodes",
                &pynetim::SusceptibleInfectedRecoveredModel::get_activated_nodes,
                R"doc(get_activated_nodes() -> set[int]

Get the set of infected nodes from the last simulation.

Returns:
    Set[int]: Set of infected nodes. Only valid when record_activated is True.
)doc")

            .def("get_activation_frequency",
                &pynetim::SusceptibleInfectedRecoveredModel::get_activation_frequency,
                R"doc(get_activation_frequency() -> list[int]

Get the infection frequency of each node.

Returns:
    List[int]: List of infection frequencies, where index i is the number of times node i was infected.
)doc")

            .def("run_monte_carlo_diffusion",
                [](pynetim::SusceptibleInfectedRecoveredModel& self, int mc_rounds, py::object random_seed_obj, bool use_multithread = false, int num_threads = 0, bool normalize = false) {
                    if (use_multithread && num_threads <= 0) {
                        throw std::invalid_argument("When multithreading is enabled, the number of threads (num_threads) must be greater than 0");
                    }
                    auto [use_random_seed, random_seed] = resolve_random_seed(random_seed_obj);
                    return self.run_monte_carlo_diffusion(mc_rounds, use_random_seed, random_seed, use_multithread, num_threads, normalize);
                },
                py::arg("mc_rounds"),
                py::arg("random_seed") = py::none(),
                py::arg("use_multithread") = false,
                py::arg("num_threads") = 0,
                py::arg("normalize") = false,
                R"doc(run_monte_carlo_diffusion(mc_rounds: int, random_seed: int | None = None, use_multithread: bool = False, num_threads: int = 0, normalize: bool = False) -> float

Run Monte Carlo simulation to compute the average influence.

Args:
    mc_rounds: Number of Monte Carlo simulation rounds, 1000-10000 is recommended.
    random_seed: Random seed for reproducible results. If None, uses the global seed (if set) or a true random seed.
    use_multithread: Whether to enable multithreading, defaults to False.
    num_threads: Number of threads, must be greater than 0 when use_multithread=True.
    normalize: Whether to normalize the result (divide by the number of graph nodes), defaults to False.

Returns:
    float: Average number of infected nodes. If normalize=True, returns the normalized infection ratio.

Raises:
    ValueError: Raised when use_multithread=True but num_threads <= 0.
)doc");
    }
}
