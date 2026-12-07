"""Backend-independent helpers for the bound validators (Range, Ge, Gt, Le, Lt)."""

import operator
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any, Literal

# Attoseconds in each numpy time unit that has a fixed length (not years or months)
_ATTOSECONDS = {
    "W": 7 * 86_400 * 10**18,
    "D": 86_400 * 10**18,
    "h": 3_600 * 10**18,
    "m": 60 * 10**18,
    "s": 10**18,
    "ms": 10**15,
    "us": 10**12,
    "ns": 10**9,
    "ps": 10**6,
    "fs": 10**3,
    "as": 1,
}


def temporal_kind(bound: Any) -> Literal["instant", "duration"] | None:
    """Whether a bound names an instant (a date or datetime) or a duration, numpy's included."""
    # numpy registers timedelta64 as an integer, so the dtype tells numpy's kinds apart
    numpy_kind = getattr(getattr(bound, "dtype", None), "kind", None)
    if numpy_kind == "M" or isinstance(bound, date):
        return "instant"
    if numpy_kind == "m" or isinstance(bound, timedelta):
        return "duration"
    return None


def is_numpy_temporal(bound: Any) -> bool:
    """Whether the bound is a numpy datetime64 or timedelta64."""
    return getattr(getattr(bound, "dtype", None), "kind", None) in ("M", "m")


def numpy_temporal_attoseconds(bound: Any) -> int:
    """
    A numpy datetime64 or timedelta64 bound as attoseconds since the epoch (or as a duration).

    Raises:
        TypeError: for NaT, for a bound without a time unit, and for a duration in years or
            months, which have no fixed length
    """
    import numpy as np

    if np.isnat(bound):
        raise TypeError(f"{bound!r} compares with nothing")
    bound_unit, multiple = np.datetime_data(bound.dtype)
    if bound_unit in ("Y", "M"):
        if bound.dtype.kind == "m":
            raise TypeError(f"{bound!r} has no fixed length")
        # Years and months start on a day, which is exact
        bound = bound.astype("datetime64[D]")
        bound_unit, multiple = "D", 1
    if bound_unit not in _ATTOSECONDS:
        raise TypeError(f"{bound!r} has no time unit")
    return int(bound.astype(np.int64)) * multiple * _ATTOSECONDS[bound_unit]


def numpy_temporal_in_unit(bound: Any, unit: str, op: Callable[[Any, Any], Any]) -> int:
    """
    A numpy datetime64 or timedelta64 bound as a count of ``unit`` since the epoch (or as a
    duration), rounded so that ``op(value, count)`` on counts of ``unit`` gives the exact
    answer of ``op(value, bound)``.

    A bound finer than the unit lies between two counts: a value is at most the bound when it
    is at most the count below it, and at least the bound when it is at least the count above.

    Raises:
        TypeError: as numpy_temporal_attoseconds does
    """
    count, remainder = divmod(numpy_temporal_attoseconds(bound), _ATTOSECONDS[unit])
    if remainder and op in (operator.lt, operator.ge):
        # count is the one below the bound; values below the bound are those at most count
        # and values at least the bound those above it, so compare with the count above
        count += 1
    return count
