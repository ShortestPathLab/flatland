"""Copying the paths that are handed to and from the planner under evaluation."""

import copy
import itertools

import numpy as np

__all__ = ["fast_copy_paths"]


def _shareable_path(path):
    """True if every location in path is a tuple of Python/numpy ints, i.e.
    immutable all the way down, so the tuples can be shared between copies.
    The set(map(type, ...)) passes stay at C speed; a per-element genexpr of
    isinstance checks was several times slower on long paths.
    """
    if set(map(type, path)) - {tuple}:
        return False
    inner_types = set(map(type, itertools.chain.from_iterable(path)))
    return all(t is int or issubclass(t, np.integer) for t in inner_types)


def fast_copy_paths(path_all):
    """Isolation copy of the paths handed to a student replan implementation.

    Equivalent to copy.deepcopy(path_all) for the documented path format
    (a list of paths, each a list of (x, y) integer location tuples): the
    location tuples are immutable, so they are shared instead of
    reconstructed. deepcopy rebuilt every tuple of every path on every
    replan call, which made it the single largest cost of an assessment
    run. Any path that does not match the documented format falls back to
    copy.deepcopy.
    """
    if type(path_all) is not list:
        return copy.deepcopy(path_all)
    copied = []
    for path in path_all:
        try:
            if type(path) is list and _shareable_path(path):
                copied.append(path[:])
                continue
        except TypeError:
            pass
        copied.append(copy.deepcopy(path))
    return copied
