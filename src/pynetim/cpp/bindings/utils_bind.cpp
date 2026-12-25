#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "utils.h"

namespace py = pybind11;

PYBIND11_MODULE(utils, m) {
    m.doc() = "PyNetIM utility functions module";

    {
        py::options options;
        options.disable_function_signatures();

        m.def("renumber_edges", [](py::object edges_obj, bool return_mapping = false) -> py::object {
            std::vector<std::tuple<int, int>> edges_list = edges_obj.cast<std::vector<std::tuple<int, int>>>();

            if (return_mapping) {
                auto [edges, o2i, i2o] = pynetim::utils::renumber_edges_full(edges_list);
                return py::make_tuple(edges, o2i, i2o);
            } else {
                return py::cast(pynetim::utils::renumber_edges_only(edges_list));
            }
        }, py::arg("edges"), py::arg("return_mapping") = false,
            R"doc(renumber_edges(edges: list[tuple[int, int]], return_mapping: bool = False) -> list[tuple[int, int]] | tuple[list[tuple[int, int]], dict, dict]

Renumber an edge list to consecutive node IDs starting from 0.

Args:
    edges: List of edges, where each element is a (u, v) tuple; node IDs can be arbitrary integers.
    return_mapping: Whether to return the mapping, defaults to False.
        If False, only the renumbered edge list is returned.
        If True, returns (edge list, original-to-internal mapping, internal-to-original mapping).

Returns:
    list[tuple[int, int]] | tuple[list[tuple[int, int]], dict, dict]:
        The renumbered edge list; when return_mapping=True, returns
        (edges, original_to_internal, internal_to_original).

Example:
    >>> from pynetim.utils import renumber_edges
    >>> edges = [(1, 2), (3, 4), (2, 5)]
    >>> new_edges = renumber_edges(edges)
    >>> new_edges, o2i, i2o = renumber_edges(edges, return_mapping=True)
)doc");
    }
}
