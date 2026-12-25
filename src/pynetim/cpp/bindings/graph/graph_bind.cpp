#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/operators.h>

#include "graph/Graph.h"

namespace py = pybind11;

PYBIND11_MODULE(graph, m) {
    m.doc() = "Graph structure module, providing an efficient C++ graph implementation";

    py::class_<pynetim::Edge>(m, "Edge")
        .def_readonly("to", &pynetim::Edge::to,
            R"doc(Target node.)doc")
        .def_readonly("weight", &pynetim::Edge::weight,
            R"doc(Edge weight.)doc")
        .def("__repr__", [](const pynetim::Edge& e) {
            return py::str("Edge(to={}, weight={})").format(e.to, e.weight);
        });

    {
        py::options options;
        options.disable_function_signatures();

        py::class_<pynetim::Graph, std::shared_ptr<pynetim::Graph>>(m, "IMGraph")
            .def(py::init([](py::object edges_obj,
                             py::object weights_obj,
                             bool directed,
                             bool renumber,
                             py::object num_nodes_obj) {
                if (!py::isinstance<py::list>(edges_obj) && !py::isinstance<py::tuple>(edges_obj)) {
                    throw py::type_error("IMGraph() invalid argument: edges must be of type list[tuple[int, int]] or list[tuple[int, int, float]].\nUsage: IMGraph(edges, weights=1.0, directed=True, renumber=True, num_nodes=None)");
                }

                std::vector<std::tuple<int, int>> edges;
                std::vector<double> tuple_weights;
                bool has_tuple_weight = false;

                auto parse_edge_item = [&](py::handle item) {
                    std::vector<py::object> values;
                    if (py::isinstance<py::tuple>(item)) {
                        values = item.cast<py::tuple>().cast<std::vector<py::object>>();
                    } else if (py::isinstance<py::list>(item)) {
                        values = item.cast<py::list>().cast<std::vector<py::object>>();
                    } else {
                        throw py::type_error("IMGraph() invalid argument: each element of edges must be a tuple/list of length 2 or 3.");
                    }
                    if (values.size() != 2 && values.size() != 3) {
                        throw py::value_error("IMGraph() invalid argument: each edge must be in the form (u, v) or (u, v, weight).");
                    }
                    edges.emplace_back(values[0].cast<int>(), values[1].cast<int>());
                    if (values.size() == 3) {
                        has_tuple_weight = true;
                        tuple_weights.push_back(values[2].cast<double>());
                    } else {
                        tuple_weights.push_back(1.0);
                    }
                };

                if (py::isinstance<py::list>(edges_obj)) {
                    for (auto item : edges_obj.cast<py::list>()) {
                        parse_edge_item(item);
                    }
                } else {
                    for (auto item : edges_obj.cast<py::tuple>()) {
                        parse_edge_item(item);
                    }
                }

                int num_nodes_hint = -1;
                if (!num_nodes_obj.is_none()) {
                    if (!py::isinstance<py::int_>(num_nodes_obj)) {
                        throw py::type_error("IMGraph() invalid argument: num_nodes must be int or None.");
                    }
                    num_nodes_hint = num_nodes_obj.cast<int>();
                }

                if (weights_obj.is_none()) {
                    if (has_tuple_weight) {
                        return std::make_shared<pynetim::Graph>(edges, tuple_weights, directed, renumber, num_nodes_hint);
                    }
                    return std::make_shared<pynetim::Graph>(edges, std::vector<double>{}, directed, renumber, num_nodes_hint);
                } else if (py::isinstance<py::float_>(weights_obj) || py::isinstance<py::int_>(weights_obj)) {
                    double uniform_weight = weights_obj.cast<double>();
                    return std::make_shared<pynetim::Graph>(edges, uniform_weight, directed, renumber, num_nodes_hint);
                } else if (py::isinstance<py::list>(weights_obj) || py::isinstance<py::tuple>(weights_obj)) {
                    std::vector<double> weights = weights_obj.cast<std::vector<double>>();
                    return std::make_shared<pynetim::Graph>(edges, weights, directed, renumber, num_nodes_hint);
                } else {
                    throw py::type_error("IMGraph() invalid argument: weights must be float, list[float] or None.\nUsage: IMGraph(edges, weights=1.0, directed=True, renumber=True, num_nodes=None)");
                }
            }),
                py::arg("edges"),
                py::arg("weights") = py::none(),
                py::arg("directed") = true,
                py::arg("renumber") = true,
                py::arg("num_nodes") = py::none(),
                R"doc(__init__(edges: list[tuple[int, int]] | list[tuple[int, int, float]], weights: float | list[float] | None = None, directed: bool = True, renumber: bool = True, num_nodes: int | None = None) -> None

Construct a graph from an edge list.

The input edge list must use consecutive node IDs starting from 0; if not, set renumber=True.
Alternatively, use the renumber_edges function to renumber nodes before building the graph.

Args:
    edges: Edge list, where each element is a (u, v) or (u, v, weight) tuple; the third item of a 3-tuple is used as the edge weight.
    weights: Edge weights. If a list, specifies the weight for each edge; if a float, applies a uniform weight; defaults to None (use tuple weights or 1.0).
    directed: Whether the graph is directed, defaults to True.
    renumber: Whether to renumber nodes. If True, nodes are renumbered to consecutive integers starting from 0. Defaults to True.
    num_nodes: Total number of nodes, used to represent isolated nodes; defaults to None (inferred from edges).

Returns:
    IMGraph: Graph object.
)doc"
            )

            .def_readonly("num_nodes", &pynetim::Graph::num_nodes,
                R"doc(Number of nodes.)doc")
            .def_readonly("num_edges", &pynetim::Graph::num_edges,
                R"doc(Number of edges.)doc")
            .def_readonly("directed", &pynetim::Graph::directed,
                R"doc(Whether the graph is directed.)doc")
            .def_readonly("edges", &pynetim::Graph::edges,
                R"doc(Edge list and weights.)doc")
            .def_readonly("original_to_internal", &pynetim::Graph::original_to_internal,
                R"doc(Mapping from original node IDs to internal IDs.)doc")
            .def_readonly("internal_to_original", &pynetim::Graph::internal_to_original,
                R"doc(Mapping from internal node IDs to original IDs.)doc")

            .def("add_edge", &pynetim::Graph::add_edge,
                py::arg("u"), py::arg("v"), py::arg("w") = 1.0,
                R"doc(add_edge(u: int, v: int, w: float = 1.0) -> None

Add a weighted edge.

Args:
    u: Source node.
    v: Target node.
    w: Edge weight, defaults to 1.0.
)doc")

            .def("add_edges",
                &pynetim::Graph::add_edges,
                py::arg("edges"), py::arg("weights") = std::vector<double>{},
                R"doc(add_edges(edges: list[tuple[int, int]], weights: list[float] = []) -> None

Add edges in batch.

Args:
    edges: Edge list, where each element is a (u, v) tuple.
    weights: List of edge weights.
)doc")

            .def("update_edge_weight", &pynetim::Graph::update_edge_weight,
                py::arg("u"), py::arg("v"), py::arg("w"),
                R"doc(update_edge_weight(u: int, v: int, w: float) -> None

Update the weight of an existing edge.

Args:
    u: Source node.
    v: Target node.
    w: New edge weight.
)doc")

            .def("remove_edge",
                &pynetim::Graph::remove_edge,
                py::arg("u"),
                py::arg("v"),
                R"doc(remove_edge(u: int, v: int) -> None

Remove an edge.

Args:
    u: Source node.
    v: Target node.
)doc")

            .def("remove_edges",
                &pynetim::Graph::remove_edges,
                py::arg("edges"),
                R"doc(remove_edges(edges: list[tuple[int, int]]) -> None

Remove edges in batch.

Args:
    edges: Edge list, where each element is a (u, v) tuple.
)doc")

            .def("out_neighbors", &pynetim::Graph::out_neighbors_list,
                py::arg("u"),
                R"doc(out_neighbors(u: int) -> list[int]

Return the out-neighbors of a node.

Args:
    u: Node ID.

Returns:
    List[int]: List of out-neighbor node IDs.
)doc")

            .def("out_neighbors_with_weights", &pynetim::Graph::out_neighbors_fast,
                py::arg("u"),
                R"doc(out_neighbors_with_weights(u: int) -> list[tuple[int, float]]

Return the out-neighbors and weights of a node.

Args:
    u: Node ID.

Returns:
    List[Tuple[int, float]]: List of (neighbor, weight) tuples.
)doc")

            .def("out_neighbors_arrays", &pynetim::Graph::out_neighbors_arrays,
                py::arg("u"),
                R"doc(out_neighbors_arrays(u: int) -> tuple[list[int], list[float]]

Return the out-neighbors of a node (array format).

Args:
    u: Node ID.

Returns:
    Tuple[List[int], List[float]]: Two parallel arrays (targets, weights) with O(1) access per element.
)doc")

            .def("in_neighbors", &pynetim::Graph::in_neighbors,
                py::arg("u"),
                R"doc(in_neighbors(u: int) -> list[int]

Return the in-neighbors of a node.

Args:
    u: Node ID.

Returns:
    List[int]: List of in-neighbor node IDs.
)doc")

            .def("out_degree", &pynetim::Graph::out_degree,
                py::arg("u"),
                R"doc(out_degree(u: int) -> int

Return the out-degree of a node.

Args:
    u: Node ID.

Returns:
    int: Out-degree.
)doc")

            .def("in_degree", &pynetim::Graph::in_degree,
                py::arg("u"),
                R"doc(in_degree(u: int) -> int

Return the in-degree of a node.

Args:
    u: Node ID.

Returns:
    int: In-degree.
)doc")

            .def("degree", &pynetim::Graph::degree,
                py::arg("u"),
                R"doc(degree(u: int) -> int

Return the degree of a node.

Args:
    u: Node ID.

Returns:
    int: Degree.
)doc")

            .def("get_all_degrees", &pynetim::Graph::get_all_degrees,
                R"doc(get_all_degrees() -> list[int]

Return the degrees of all nodes.

Returns:
    List[int]: List of degrees.
)doc")

            .def("get_all_in_degrees", &pynetim::Graph::get_all_in_degrees,
                R"doc(get_all_in_degrees() -> list[int]

Return the in-degrees of all nodes.

Returns:
    List[int]: List of in-degrees.
)doc")

            .def("get_all_out_degrees", &pynetim::Graph::get_all_out_degrees,
                R"doc(get_all_out_degrees() -> list[int]

Return the out-degrees of all nodes.

Returns:
    List[int]: List of out-degrees.
)doc")

            .def("batch_out_degree", &pynetim::Graph::batch_out_degree,
                py::arg("nodes"),
                R"doc(batch_out_degree(nodes: list[int]) -> list[int]

Return the out-degrees of the specified nodes in batch.

Args:
    nodes: List of node IDs.

Returns:
    List[int]: List of out-degrees.
)doc")

            .def("batch_in_degree", &pynetim::Graph::batch_in_degree,
                py::arg("nodes"),
                R"doc(batch_in_degree(nodes: list[int]) -> list[int]

Return the in-degrees of the specified nodes in batch.

Args:
    nodes: List of node IDs.

Returns:
    List[int]: List of in-degrees.
)doc")

            .def("batch_degree", &pynetim::Graph::batch_degree,
                py::arg("nodes"),
                R"doc(batch_degree(nodes: list[int]) -> list[int]

Return the degrees of the specified nodes in batch.

Args:
    nodes: List of node IDs.

Returns:
    List[int]: List of degrees.
)doc")

            .def("batch_out_neighbors", &pynetim::Graph::batch_out_neighbors,
                py::arg("nodes"),
                R"doc(batch_out_neighbors(nodes: list[int]) -> list[list[int]]

Return the out-neighbors of the specified nodes in batch.

Args:
    nodes: List of node IDs.

Returns:
    List[List[int]]: List of out-neighbor node ID lists for each node.
)doc")

            .def("batch_out_neighbors_with_weights", &pynetim::Graph::batch_out_neighbors_with_weights,
                py::arg("nodes"),
                R"doc(batch_out_neighbors_with_weights(nodes: list[int]) -> list[list[tuple[int, float]]]

Return the out-neighbors and weights of the specified nodes in batch.

Args:
    nodes: List of node IDs.

Returns:
    List[List[Tuple[int, float]]]: List of (neighbor, weight) tuple lists for each node.
)doc")

            .def("batch_get_edge_weight", &pynetim::Graph::batch_get_edge_weight,
                py::arg("edges"), py::arg("default_value") = 0.0, py::arg("raise_on_missing") = false,
                R"doc(batch_get_edge_weight(edges: list[tuple[int, int]], default_value: float = 0.0, raise_on_missing: bool = False) -> list[float]

Return the weights of the specified edges in batch.

Args:
    edges: Edge list, where each element is a (u, v) tuple.
    default_value: Default value returned when the edge does not exist, defaults to 0.0. Ignored when raise_on_missing=True.
    raise_on_missing: Whether to raise an exception when the edge does not exist, defaults to False.

Returns:
    List[float]: List of weights.

Raises:
    RuntimeError: When raise_on_missing=True and the edge does not exist.
)doc")

            .def("get_adj_list", &pynetim::Graph::get_adj_list,
                py::return_value_policy::reference_internal,
                R"doc(get_adj_list() -> list[list[Edge]]

Return the complete adjacency list.

Returns:
    List[List[Edge]]: List of lists of Edge objects.
)doc")

            .def("get_adj_list_py", &pynetim::Graph::get_adj_list_py,
                R"doc(get_adj_list_py() -> list[list[tuple[int, float]]]

Return the adjacency list in a Python-friendly format.

Returns:
    List[List[Tuple[int, float]]]: List of lists of (neighbor, weight) tuples.
)doc")

            .def("get_adj_matrix", &pynetim::Graph::get_adj_matrix,
                R"doc(get_adj_matrix() -> list[list[float]]

Return the dense adjacency matrix.

Returns:
    List[List[float]]: Adjacency matrix.
)doc")

            .def("get_adj_matrix_sparse", &pynetim::Graph::get_adj_matrix_sparse,
                R"doc(get_adj_matrix_sparse() -> list[tuple[int, int, float]]

Return the sparse adjacency matrix.

Returns:
    List[Tuple[int, int, float]]: List of (u, v, weight) tuples.
)doc")

            .def("get_edge_weight", &pynetim::Graph::get_edge_weight,
                py::arg("u"), py::arg("v"),
                R"doc(get_edge_weight(u: int, v: int) -> float

Get the edge weight. Raises an exception if the edge does not exist.

Args:
    u: Source node.
    v: Target node.

Returns:
    float: Edge weight.

Raises:
    RuntimeError: The edge does not exist.
)doc")

            .def("has_edge", &pynetim::Graph::has_edge,
                py::arg("u"), py::arg("v"),
                R"doc(has_edge(u: int, v: int) -> bool

Check whether an edge exists.

Args:
    u: Source node.
    v: Target node.

Returns:
    bool: Returns True if the edge exists, otherwise False.
)doc")

            .def("__repr__", &pynetim::Graph::__repr__);
    }
}
