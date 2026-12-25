#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "diffusion_model/py_diffusion_model_base.h"
#include "resolve_seed.h"

namespace py = pybind11;
namespace pynetim {

class PyDiffusionModelBaseTrampoline : public PyDiffusionModelBase {
public:
    using PyDiffusionModelBase::PyDiffusionModelBase;

    int run_single_trial(
        std::mt19937& rng,
        std::uniform_real_distribution<double>& dist,
        const std::set<int>& trial_seeds,
        std::set<int>* activated_nodes = nullptr,
        std::vector<int>* activation_count = nullptr) const override {

        py::gil_scoped_acquire gil;

        py::list seeds_list;
        for (int s : trial_seeds) {
            seeds_list.append(s);
        }

        try {
            py::object self = py::cast(this);
            py::object result = self.attr("run_single_trial")(
                seeds_list,
                py::cast(static_cast<unsigned int>(rng()))
            );

            auto tuple_result = py::cast<py::tuple>(result);
            int count = py::cast<int>(tuple_result[0]);

            if (activated_nodes != nullptr) {
                *activated_nodes = py::cast<std::set<int>>(tuple_result[1]);
            }

            if (activation_count != nullptr) {
                py::list count_list = py::cast<py::list>(tuple_result[2]);
                activation_count->clear();
                activation_count->reserve(py::len(count_list));
                for (auto item : count_list) {
                    activation_count->push_back(py::cast<int>(item));
                }
            }

            return count;
        } catch (const py::error_already_set&) {
            throw;
        } catch (const std::exception& e) {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            throw;
        }
    }
};

}

PYBIND11_MODULE(py_diffusion_model_base, m) {
    m.doc() = "Python-compatible diffusion model base class for custom diffusion logic";

    {
        py::options options;
        options.disable_function_signatures();

        py::class_<pynetim::PyDiffusionModelBase, pynetim::PyDiffusionModelBaseTrampoline>(m, "PyDiffusionModelBase")
            .def(py::init([](py::object graph_obj, const std::set<int>& seeds,
                             py::object py_override, bool record_activated, bool record_activation_frequency) {
                try {
                    auto graph_ptr = py::cast<std::shared_ptr<pynetim::Graph>>(graph_obj);
                    return std::make_unique<pynetim::PyDiffusionModelBaseTrampoline>(
                        graph_ptr, seeds, py_override, record_activated, record_activation_frequency);
                } catch (const py::cast_error&) {
                    throw py::type_error("PyDiffusionModelBase() invalid argument: graph must be of type IMGraph.\nUsage: PyDiffusionModelBase(graph, seeds, py_override=None, record_activated=False, record_activation_frequency=False)");
                }
            }),
                py::arg("graph"),
                py::arg("seeds"),
                py::arg("py_override") = py::none(),
                py::arg("record_activated") = false,
                py::arg("record_activation_frequency") = false,
                py::keep_alive<0, 1>(),
                R"doc(__init__(graph: IMGraph, seeds: set[int], py_override: object = None, record_activated: bool = False, record_activation_frequency: bool = False) -> None

Construct the Python-compatible diffusion model base class.

Args:
    graph: Graph object.
    seeds: Initial seed node set.
    py_override: Python override object, defaults to None.
    record_activated: Whether to record activated nodes, defaults to False.
    record_activation_frequency: Whether to record activation frequency, defaults to False.
)doc")

            .def_property_readonly("graph", &pynetim::PyDiffusionModelBase::graph,
                R"doc(Get the graph object.)doc")

            .def("set_seeds", &pynetim::PyDiffusionModelBase::set_seeds,
                py::arg("new_seeds"),
                R"doc(set_seeds(new_seeds: set[int]) -> None

Update the seed node set.

Args:
    new_seeds: New seed node set.
)doc")

            .def("set_record_activated", &pynetim::PyDiffusionModelBase::set_record_activated,
                py::arg("record"),
                R"doc(set_record_activated(record: bool) -> None

Enable or disable recording of activated nodes.

Args:
    record: Whether to record activated nodes.
)doc")

            .def("set_record_activation_frequency", &pynetim::PyDiffusionModelBase::set_record_activation_frequency,
                py::arg("record"),
                R"doc(set_record_activation_frequency(record: bool) -> None

Enable or disable recording of activation frequency.

Args:
    record: Whether to record activation frequency.
)doc")

            .def("run_single_simulation",
                [](pynetim::PyDiffusionModelBase& self, py::object random_seed_obj) {
                    auto [use_random_seed, random_seed] = pynetim_bind::resolve_random_seed(random_seed_obj);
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
                [](const pynetim::PyDiffusionModelBase& self) {
                    return self.get_activated_nodes();
                },
                R"doc(get_activated_nodes() -> set[int]

Get the set of activated nodes from the last simulation.

Returns:
    Set[int]: Set of activated nodes.
)doc")

            .def("get_activation_frequency",
                [](const pynetim::PyDiffusionModelBase& self) {
                    return self.get_activation_frequency();
                },
                R"doc(get_activation_frequency() -> list[int]

Get the activation frequency of each node.

Returns:
    List[int]: List of activation frequencies.
)doc")

            .def("run_monte_carlo_diffusion",
                [](pynetim::PyDiffusionModelBase& self, int mc_rounds, py::object random_seed_obj,
                   bool use_multithread, int num_threads, bool normalize) {
                    if (use_multithread && num_threads <= 0) {
                        throw std::invalid_argument("When multithreading is enabled, the number of threads (num_threads) must be greater than 0");
                    }
                    auto [use_random_seed, random_seed] = pynetim_bind::resolve_random_seed(random_seed_obj);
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

Note:
    In multithreaded mode, execution is limited by the Python GIL and cannot truly run in parallel.
    Consider using BaseMultiprocessDiffusionModel for true parallel computation.
)doc")

            .def("set_py_override", &pynetim::PyDiffusionModelBase::set_py_override,
                py::arg("obj"),
                R"doc(set_py_override(obj: object) -> None

Set the Python override object.

Args:
    obj: Python override object used for custom diffusion logic.
)doc")

            .def("get_py_override", &pynetim::PyDiffusionModelBase::get_py_override,
                R"doc(get_py_override() -> object

Get the Python override object.

Returns:
    object: Python override object.
)doc");
    }
}
