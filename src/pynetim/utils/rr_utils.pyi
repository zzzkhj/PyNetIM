"""Type stubs for C++ utilities related to reverse reachable sets."""

from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from ..graph import IMGraph


def sample_rr_set_ic(graph: 'IMGraph', seed: int | None = None) -> List[int]:
    """Sample an RR set for the IC model.

    Args:
        graph: IMGraph graph object.
        seed: Optional random seed.

    Returns:
        List[int]: List of nodes in the RR set.
    """
    ...


def sample_rr_set_lt(graph: 'IMGraph', seed: int | None = None) -> List[int]:
    """Sample an RR set for the LT model.

    Args:
        graph: IMGraph graph object.
        seed: Optional random seed.

    Returns:
        List[int]: List of nodes in the RR set.
    """
    ...


def generate_rr_sets(
    graph: 'IMGraph',
    num_sets: int,
    model: str = "IC",
    seed: int | None = None
) -> List[List[int]]:
    """Generate multiple RR sets.

    Args:
        graph: IMGraph graph object.
        num_sets: Number of RR sets to generate.
        model: Diffusion model, supports 'IC' or 'LT'; defaults to 'IC'.
        seed: Optional random seed.

    Returns:
        List[List[int]]: List of RR sets.
    """
    ...
