#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <memory>
#include "algorithms/base_ris_algorithm.h"
#include "graph/Graph.h"
#include "resolve_seed.h"

namespace py = pybind11;

namespace {

using pynetim_bind::resolve_random_seed_opt;

}

PYBIND11_MODULE(base_ris_algorithm, m) {
    m.doc() = "Base RIS algorithm module";

    {
        py::options options;
        options.disable_function_signatures();

        py::class_<pynetim::BaseRISAlgorithm, std::shared_ptr<pynetim::BaseRISAlgorithm>>(m, "BaseRISAlgorithm")
        .def(py::init([](py::object graph_obj,
                         const std::string& model,
                         py::object random_seed_obj,
                         bool verbose) {
            std::shared_ptr<pynetim::Graph> graph_ptr;
            try {
                graph_ptr = py::cast<std::shared_ptr<pynetim::Graph>>(graph_obj);
            } catch (const py::cast_error&) {
                throw py::type_error("BaseRISAlgorithm() invalid argument: graph must be of type IMGraph.\nUsage: BaseRISAlgorithm(graph, model, random_seed=None, verbose=False)");
            }
            return std::make_shared<pynetim::BaseRISAlgorithm>(graph_ptr, model, resolve_random_seed_opt(random_seed_obj), verbose);
        }),
            py::arg("graph"),
            py::arg("model"),
            py::arg("random_seed") = py::none(),
            py::arg("verbose") = false,
            R"doc(__init__(graph: IMGraph, model: str, random_seed: int | None = None, verbose: bool = False) -> None

Initialize the base RIS algorithm.

Args:
    graph: Graph object.
    model: Diffusion model, supports 'IC' or 'LT'.
    random_seed: Random seed, defaults to None (random each time).
    verbose: Whether to display key process logs, defaults to False.
)doc")

        .def("run", &pynetim::BaseRISAlgorithm::run,
            py::arg("k"),
            py::arg("num_rr_sets"),
            R"doc(run(k: int, num_rr_sets: int) -> set[int]

Run the RIS algorithm to select seed nodes.

Args:
    k: Number of seed nodes to select.
    num_rr_sets: Number of RR sets to sample; larger values give more accurate results.

Returns:
    set[int]: Set of selected seed nodes.
)doc")

        .def("get_seeds", &pynetim::BaseRISAlgorithm::getSeeds,
            R"doc(get_seeds() -> set[int]

Get the seed set selected by the last run.

Returns:
    set[int]: Set of seed nodes.
)doc");
    }
}
