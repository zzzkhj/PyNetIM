#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <memory>
#include "algorithms/opim_algorithm.h"
#include "graph/Graph.h"

namespace py = pybind11;

#include "resolve_seed.h"

namespace {

using pynetim_bind::resolve_random_seed_opt;

}

PYBIND11_MODULE(opim_algorithm, m) {
    m.doc() = "OPIM algorithm module, providing the Online Processing for Influence Maximization algorithm";

    {
        py::options options;
        options.disable_function_signatures();

        py::class_<pynetim::OPIMAlgorithm, pynetim::BaseRISAlgorithm, std::shared_ptr<pynetim::OPIMAlgorithm>>(m, "OPIMAlgorithm")
        .def(py::init([](py::object graph_obj,
                         const std::string& model,
                         py::object random_seed_obj,
                         bool verbose) {
            std::shared_ptr<pynetim::Graph> graph_ptr;
            try {
                graph_ptr = py::cast<std::shared_ptr<pynetim::Graph>>(graph_obj);
            } catch (const py::cast_error&) {
                throw py::type_error("OPIMAlgorithm() invalid argument: graph must be of type IMGraph.\nUsage: OPIMAlgorithm(graph, model, random_seed=None, verbose=False)");
            }
            return std::make_shared<pynetim::OPIMAlgorithm>(graph_ptr, model, resolve_random_seed_opt(random_seed_obj), verbose);
        }),
            py::arg("graph"),
            py::arg("model"),
            py::arg("random_seed") = py::none(),
            py::arg("verbose") = false,
            R"doc(__init__(graph: IMGraph, model: str, random_seed: int | None = None, verbose: bool = False) -> None

Initialize the OPIM algorithm.

OPIM (Online Processing for Influence Maximization) uses two independent sets of RR sets:
- R1 is used for greedy selection of seed nodes
- R2 is used to validate the influence of the selected seeds

References:
    Jing Tang, Xueyan Tang, Xiaokui Xiao, Junsong Yuan,
    "Online Processing Algorithms for Influence Maximization,"
    in Proc. ACM SIGMOD, 2018.

Args:
    graph: Graph object.
    model: Diffusion model, supports 'IC' or 'LT'.
    random_seed: Random seed, defaults to None (uses global seed or random).
    verbose: Whether to display key process logs, defaults to False.
)doc")

        .def("run", &pynetim::OPIMAlgorithm::run,
            py::arg("k"),
            py::arg("num_rr_sets"),
            py::arg("delta") = -1.0,
            R"doc(run(k: int, num_rr_sets: int, delta: float = -1.0) -> set[int]

Run the OPIM algorithm to select seed nodes.

OPIM uses a fixed number of RR sets, with the training set and validation set having the same size.

Args:
    k: Number of seed nodes to select.
    num_rr_sets: Number of RR sets used by each of the training and validation sets.
    delta: Failure probability parameter, defaults to 1/n.

Returns:
    set[int]: Set of selected seed nodes.
)doc")

        .def("get_seeds", &pynetim::OPIMAlgorithm::getSeeds,
            R"doc(get_seeds() -> set[int]

Get the seed set selected by the last run.

Returns:
    set[int]: Set of seed nodes.
)doc")

        .def("get_approximation", &pynetim::OPIMAlgorithm::getApproximation,
            R"doc(get_approximation() -> float

Get the approximation guarantee of the last run.

Returns:
    float: Approximation guarantee α.
)doc")

        .def("get_influence", &pynetim::OPIMAlgorithm::getInfluence,
            R"doc(get_influence() -> float

Get the estimated influence of the last run (via the R2 validation set).

Returns:
    float: Estimated influence.
)doc");

        py::class_<pynetim::OPIMCAlgorithm, pynetim::OPIMAlgorithm,
                   std::shared_ptr<pynetim::OPIMCAlgorithm>>(m, "OPIMCAlgorithm")
        .def(py::init([](std::shared_ptr<pynetim::Graph> graph,
                         const std::string& model,
                         py::object random_seed_obj,
                         bool verbose) {
            return std::make_shared<pynetim::OPIMCAlgorithm>(graph, model, resolve_random_seed_opt(random_seed_obj), verbose);
        }),
            py::arg("graph"),
            py::arg("model"),
            py::arg("random_seed") = py::none(),
            py::arg("verbose") = false,
            R"doc(__init__(graph: IMGraph, model: str, random_seed: int | None = None, verbose: bool = False) -> None

Initialize the OPIM-C algorithm.

OPIM-C is the adaptive version of OPIM, iteratively increasing the number of RR sets
until the (1-1/e-ε) approximation guarantee is reached.

References:
    Jing Tang, Xueyan Tang, Xiaokui Xiao, Junsong Yuan,
    "Online Processing Algorithms for Influence Maximization,"
    in Proc. ACM SIGMOD, 2018.

Args:
    graph: Graph object.
    model: Diffusion model, supports 'IC' or 'LT'.
    random_seed: Random seed, defaults to None (uses global seed or random).
    verbose: Whether to display key process logs, defaults to False.
)doc")

        .def("run", &pynetim::OPIMCAlgorithm::run,
            py::arg("k"),
            py::arg("epsilon"),
            py::arg("delta") = -1.0,
            R"doc(run(k: int, epsilon: float, delta: float = -1.0) -> set[int]

Run the OPIM-C algorithm to select seed nodes.

OPIM-C automatically iteratively increases the number of RR sets until the target approximation guarantee is reached.

Args:
    k: Number of seed nodes to select.
    epsilon: Error threshold; the algorithm returns a (1-1/e-ε)-approximate solution.
    delta: Failure probability parameter, defaults to 1/n.

Returns:
    set[int]: Set of selected seed nodes.
)doc");
    }
}
