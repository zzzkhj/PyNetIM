"""Type stubs for C++ bindings of graph utility functions."""

from typing import List, Tuple, Dict, Union, overload

@overload
def renumber_edges(edges: List[Tuple[int, int]], return_mapping: bool = False) -> List[Tuple[int, int]]:
    """Renumber an edge list into consecutive node IDs starting from 0.

    Args:
        edges: Edge list, each element is a (u, v) tuple; node IDs can be arbitrary integers.
        return_mapping: Whether to return the mappings; defaults to False.

    Returns:
        List[Tuple[int, int]]: Renumbered edge list.
    """
    ...

@overload
def renumber_edges(edges: List[Tuple[int, int]], return_mapping: bool = True) -> Tuple[List[Tuple[int, int]], Dict[int, int], List[int]]:
    """Renumber an edge list into consecutive node IDs starting from 0.

    Args:
        edges: Edge list, each element is a (u, v) tuple; node IDs can be arbitrary integers.
        return_mapping: Whether to return the mappings; defaults to False.

    Returns:
        Tuple[List[Tuple[int, int]], Dict[int, int], List[int]]:
            (renumbered edge list, original-to-internal mapping, internal-to-original mapping).
    """
    ...
