#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "../include/rr_utils.h"
#include "../include/graph/Graph.h"

namespace py = pybind11;

PYBIND11_MODULE(rr_utils, m) {
    m.doc() = "RR set generation utility functions";

    {
        py::options options;
        options.disable_function_signatures();

        m.def("sample_rr_set_ic", [](
            std::shared_ptr<pynetim::Graph> graph,
            py::object seed_obj
        ) -> std::vector<int> {
            std::mt19937 rng;
            if (!seed_obj.is_none()) {
                rng.seed(seed_obj.cast<int>());
            } else {
                std::random_device rd;
                rng.seed(rd());
            }
            return pynetim::utils::sampleRRSetIC(graph, rng);
        }, py::arg("graph"), py::arg("seed") = py::none(),
            R"doc(sample_rr_set_ic(graph: IMGraph, seed: int | None = None) -> list[int]

Sample an RR set for the IC model.

Args:
    graph: IMGraph graph object.
    seed: Optional random seed.

Returns:
    list[int]: List of nodes in the RR set.

Example:
    >>> from pynetim.utils import sample_rr_set_ic
    >>> rr_set = sample_rr_set_ic(graph, seed=42)
)doc");

        m.def("sample_rr_set_lt", [](
            std::shared_ptr<pynetim::Graph> graph,
            py::object seed_obj
        ) -> std::vector<int> {
            std::mt19937 rng;
            if (!seed_obj.is_none()) {
                rng.seed(seed_obj.cast<int>());
            } else {
                std::random_device rd;
                rng.seed(rd());
            }
            return pynetim::utils::sampleRRSetLT(graph, rng);
        }, py::arg("graph"), py::arg("seed") = py::none(),
            R"doc(sample_rr_set_lt(graph: IMGraph, seed: int | None = None) -> list[int]

Sample an RR set for the LT model.

Args:
    graph: IMGraph graph object.
    seed: Optional random seed.

Returns:
    list[int]: List of nodes in the RR set.

Example:
    >>> from pynetim.utils import sample_rr_set_lt
    >>> rr_set = sample_rr_set_lt(graph, seed=42)
)doc");

        m.def("generate_rr_sets", &pynetim::utils::generateRRSets,
            py::arg("graph"), py::arg("num_sets"), py::arg("model") = "IC", py::arg("seed") = py::none(),
            R"doc(generate_rr_sets(graph: IMGraph, num_sets: int, model: str = 'IC', seed: int | None = None) -> list[list[int]]

Generate multiple RR sets.

Args:
    graph: IMGraph graph object.
    num_sets: Number of RR sets to generate.
    model: Diffusion model, supports 'IC' or 'LT', defaults to 'IC'.
    seed: Optional random seed.

Returns:
    list[list[int]]: List of RR sets.

Example:
    >>> from pynetim.utils import generate_rr_sets
    >>> rr_sets = generate_rr_sets(graph, 1000, model='IC', seed=42)
)doc");
    }
}
