#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <memory>
#include "algorithms/imm_algorithm.h"
#include "graph/Graph.h"

namespace py = pybind11;

#include "resolve_seed.h"

namespace {

using pynetim_bind::resolve_random_seed_opt;

}

PYBIND11_MODULE(imm_algorithm, m) {
    m.doc() = "IMM algorithm module";

    {
        py::options options;
        options.disable_function_signatures();

        py::class_<pynetim::IMMAlgorithm, pynetim::BaseRISAlgorithm,
                   std::shared_ptr<pynetim::IMMAlgorithm>>(m, "IMMAlgorithm")
        .def(py::init([](py::object graph_obj,
                         const std::string& model,
                         double epsilon,
                         int l,
                         py::object random_seed_obj,
                         bool verbose) {
            std::shared_ptr<pynetim::Graph> graph_ptr;
            try {
                graph_ptr = py::cast<std::shared_ptr<pynetim::Graph>>(graph_obj);
            } catch (const py::cast_error&) {
                throw py::type_error("IMMAlgorithm() invalid argument: graph must be of type IMGraph.\nUsage: IMMAlgorithm(graph, model, epsilon=0.5, l=1, random_seed=None, verbose=False)");
            }
            return std::make_shared<pynetim::IMMAlgorithm>(graph_ptr, model, epsilon, l, resolve_random_seed_opt(random_seed_obj), verbose);
        }),
            py::arg("graph"),
            py::arg("model"),
            py::arg("epsilon") = 0.5,
            py::arg("l") = 1,
            py::arg("random_seed") = py::none(),
            py::arg("verbose") = false,
            R"doc(__init__(graph: IMGraph, model: str, epsilon: float = 0.5, l: int = 1, random_seed: int | None = None, verbose: bool = False) -> None

Initialize the IMM algorithm.

Args:
    graph: Graph object.
    model: Diffusion model, supports 'IC' or 'LT'.
    epsilon: Approximation parameter ε, defaults to 0.5.
    l: Failure probability parameter, defaults to 1.
    random_seed: Random seed, defaults to None (uses global seed or random).
    verbose: Whether to display key process logs, defaults to False.
)doc")

        .def("run", py::overload_cast<int>(&pynetim::IMMAlgorithm::run),
            py::arg("k"),
            R"doc(run(k: int) -> set[int]

Run the IMM algorithm to select seed nodes.

IMM automatically estimates the optimal number of samples, so there is no need to specify it manually.

Args:
    k: Number of seed nodes to select.

Returns:
    set[int]: Set of selected seed nodes.
)doc");
    }
}
