#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <memory>
#include "algorithms/tim_algorithm.h"
#include "graph/Graph.h"

namespace py = pybind11;

#include "resolve_seed.h"

namespace {

using pynetim_bind::resolve_random_seed_opt;

}

PYBIND11_MODULE(tim_algorithm, m) {
    m.doc() = "TIM/TIM+ algorithm module";

    {
        py::options options;
        options.disable_function_signatures();

        py::class_<pynetim::TIMAlgorithm, pynetim::BaseRISAlgorithm,
                   std::shared_ptr<pynetim::TIMAlgorithm>>(m, "TIMAlgorithm")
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
                throw py::type_error("TIMAlgorithm() invalid argument: graph must be of type IMGraph.\nUsage: TIMAlgorithm(graph, model, epsilon=0.5, l=1, random_seed=None, verbose=False)");
            }
            return std::make_shared<pynetim::TIMAlgorithm>(graph_ptr, model, epsilon, l, resolve_random_seed_opt(random_seed_obj), verbose);
        }),
            py::arg("graph"),
            py::arg("model"),
            py::arg("epsilon") = 0.5,
            py::arg("l") = 1,
            py::arg("random_seed") = py::none(),
            py::arg("verbose") = false,
            R"doc(__init__(graph: IMGraph, model: str, epsilon: float = 0.5, l: int = 1, random_seed: int | None = None, verbose: bool = False) -> None

Initialize the TIM algorithm.

Args:
    graph: Graph object.
    model: Diffusion model, supports 'IC' or 'LT'.
    epsilon: Approximation parameter ε, defaults to 0.5.
    l: Failure probability parameter, defaults to 1.
    random_seed: Random seed, defaults to None (uses global seed or random).
    verbose: Whether to display key process logs, defaults to False.
)doc")

        .def("run", py::overload_cast<int>(&pynetim::TIMAlgorithm::run),
            py::arg("k"),
            R"doc(run(k: int) -> set[int]

Run the TIM algorithm to select seed nodes.

Args:
    k: Number of seed nodes to select.

Returns:
    set[int]: Set of selected seed nodes.
)doc");

        py::class_<pynetim::TIMPlusAlgorithm, pynetim::BaseRISAlgorithm,
                   std::shared_ptr<pynetim::TIMPlusAlgorithm>>(m, "TIMPlusAlgorithm")
        .def(py::init([](std::shared_ptr<pynetim::Graph> graph,
                         const std::string& model,
                         double epsilon,
                         int l,
                         py::object random_seed_obj,
                         bool verbose) {
            return std::make_shared<pynetim::TIMPlusAlgorithm>(graph, model, epsilon, l, resolve_random_seed_opt(random_seed_obj), verbose);
        }),
            py::arg("graph"),
            py::arg("model"),
            py::arg("epsilon") = 0.5,
            py::arg("l") = 1,
            py::arg("random_seed") = py::none(),
            py::arg("verbose") = false,
            R"doc(__init__(graph: IMGraph, model: str, epsilon: float = 0.5, l: int = 1, random_seed: int | None = None, verbose: bool = False) -> None

Initialize the TIM+ algorithm.

TIM+ improves the sampling strategy of TIM and is usually faster than TIM.

Args:
    graph: Graph object.
    model: Diffusion model, supports 'IC' or 'LT'.
    epsilon: Approximation parameter ε, defaults to 0.5.
    l: Failure probability parameter, defaults to 1.
    random_seed: Random seed, defaults to None (uses global seed or random).
    verbose: Whether to display key process logs, defaults to False.
)doc")

        .def("run", py::overload_cast<int>(&pynetim::TIMPlusAlgorithm::run),
            py::arg("k"),
            R"doc(run(k: int) -> set[int]

Run the TIM+ algorithm to select seed nodes.

Args:
    k: Number of seed nodes to select.

Returns:
    set[int]: Set of selected seed nodes.
)doc");
    }
}
