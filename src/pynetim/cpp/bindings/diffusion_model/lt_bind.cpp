#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "diffusion_model/linear_threshold.h"

namespace py = pybind11;

#include "resolve_seed.h"

namespace {

using pynetim_bind::resolve_random_seed;

}

PYBIND11_MODULE(linear_threshold_model, m) {
    m.doc() = "Linear Threshold model (LT) for simulating influence diffusion in social networks";

    {
        py::options options;
        options.disable_function_signatures();

        py::class_<pynetim::LinearThresholdModel>(m, "LinearThresholdModel")
            .def(py::init([](py::object graph_obj, const std::set<int>& seeds, double theta_l, double theta_h, bool record_activated, bool record_activation_frequency) {
                try {
                    auto graph_ptr = py::cast<std::shared_ptr<pynetim::Graph>>(graph_obj);
                    return std::make_unique<pynetim::LinearThresholdModel>(graph_ptr, seeds, theta_l, theta_h, record_activated, record_activation_frequency);
                } catch (const py::cast_error&) {
                    throw py::type_error("LinearThresholdModel() invalid argument: graph must be of type IMGraph.\nUsage: LinearThresholdModel(graph, seeds, theta_l=0.0, theta_h=1.0, record_activated=False, record_activation_frequency=False)");
                }
            }),
                py::arg("graph"), py::arg("seeds"), py::arg("theta_l") = 0.0, py::arg("theta_h") = 1.0, py::arg("record_activated") = false, py::arg("record_activation_frequency") = false,
                py::keep_alive<0, 1>(),
                R"doc(__init__(graph: IMGraph, seeds: set[int], theta_l: float = 0.0, theta_h: float = 1.0, record_activated: bool = False, record_activation_frequency: bool = False) -> None

Construct the Linear Threshold model.

Args:
    graph: Graph object.
    seeds: Initial seed node set.
    theta_l: Lower bound of the threshold, defaults to 0.0.
    theta_h: Upper bound of the threshold, defaults to 1.0.
    record_activated: Whether to record activated nodes, defaults to False.
    record_activation_frequency: Whether to record activation frequency, defaults to False.
)doc")

            .def("set_seeds", &pynetim::LinearThresholdModel::set_seeds,
                py::arg("new_seeds"),
                R"doc(set_seeds(new_seeds: set[int]) -> None

Update the seed node set.

Args:
    new_seeds: New seed node set.
)doc")

            .def("set_record_activated", &pynetim::LinearThresholdModel::set_record_activated,
                py::arg("record"),
                R"doc(set_record_activated(record: bool) -> None

Enable or disable recording of activated nodes.

Args:
    record: Whether to record activated nodes.
)doc")

            .def("set_record_activation_frequency", &pynetim::LinearThresholdModel::set_record_activation_frequency,
                py::arg("record"),
                R"doc(set_record_activation_frequency(record: bool) -> None

Enable or disable recording of activation frequency.

Args:
    record: Whether to record activation frequency.
)doc")

            .def("run_single_simulation",
                [](pynetim::LinearThresholdModel& self, py::object random_seed_obj) {
                    auto [use_random_seed, random_seed] = resolve_random_seed(random_seed_obj);
                    return self.run_single_simulation(use_random_seed, random_seed);
                },
                py::arg("random_seed") = py::none(),
                R"doc(run_single_simulation(random_seed: int | None = None) -> int

Run a single diffusion simulation.

Args:
    random_seed: Random seed for reproducible results. If None, uses the global seed (if set) or a true random seed.

Returns:
    int: Number of nodes activated in this simulation.
)doc")

            .def("get_activated_nodes",
                &pynetim::LinearThresholdModel::get_activated_nodes,
                R"doc(get_activated_nodes() -> set[int]

Get the set of activated nodes from the last simulation.

Returns:
    Set[int]: Set of activated nodes. Only valid when record_activated is True.
)doc")

            .def("get_activation_frequency",
                &pynetim::LinearThresholdModel::get_activation_frequency,
                R"doc(get_activation_frequency() -> list[int]

Get the activation frequency of each node.

Returns:
    List[int]: List of activation frequencies, where index i is the number of times node i was activated.
)doc")

            .def("run_monte_carlo_diffusion",
                [](pynetim::LinearThresholdModel& self, int mc_rounds, py::object random_seed_obj, bool use_multithread = false, int num_threads = 0, bool normalize = false) {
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
    float: Average number of activated nodes. If normalize=True, returns the normalized influence ratio.

Raises:
    ValueError: Raised when use_multithread=True but num_threads <= 0.
)doc");
    }
}
