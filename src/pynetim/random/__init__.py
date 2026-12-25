"""Random seed management for C++ modules.

This module only controls the random seed for PyNetIM's internal C++ modules
(diffusion models, RIS algorithms, etc.). C++ modules obtain the global seed
by calling back into Python via pybind11.

Random seeds at the Python level (Python random, NumPy, PyTorch, etc.) are
managed by the user; this module does not interfere with them.

Example:
    >>> import pynetim
    >>> pynetim.random.seed(42)
    >>> # Random operations in C++ modules are now reproducible
"""

from typing import Optional

_global_seed: Optional[int] = None


def seed(seed_value: int) -> None:
    """Set the global random seed for C++ modules.

    C++ modules (diffusion models, RIS algorithms, etc.) obtain this seed via a
    Python callback when invoked. This only affects the random behavior of
    PyNetIM's internal C++ modules and does not affect Python random, NumPy,
    PyTorch, etc.

    Args:
        seed_value: Random seed value.

    Example:
        >>> import pynetim
        >>> pynetim.random.seed(42)
        >>> # Random operations in C++ modules are now reproducible
    """
    global _global_seed
    _global_seed = seed_value


def clear_seed() -> None:
    """Clear the global random seed for C++ modules.

    After clearing, C++ modules will use true randomness.
    """
    global _global_seed
    _global_seed = None


def get_random_seed() -> Optional[int]:
    """Get the current global random seed.

    C++ modules call this function via pybind11 callbacks to obtain the global seed.

    Returns:
        int | None: Current seed value, or None if not set.
    """
    return _global_seed


def has_seed() -> bool:
    """Check whether the global random seed has been set.

    Returns:
        bool: True if set, otherwise False.
    """
    return _global_seed is not None


__all__ = ['seed', 'clear_seed', 'get_random_seed', 'has_seed']
