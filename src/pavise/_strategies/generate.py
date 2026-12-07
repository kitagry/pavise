"""Vectorized generation of column values with numpy.

Each column, and each use of randomness within it, draws from its own random stream seeded by
(seed, column, purpose). Values are drawn row by row in order, so generating fewer rows gives
the leading rows of a larger draw. That lets hypothesis shrink a failing DataFrame by its row
count while the rows that made it fail stay the same.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
from hypothesis.errors import InvalidArgument

from pavise._strategies.plan import (
    ALPHABET_SIZE,
    INTEGER_KINDS,
    ColumnPlan,
    float_ordinal,
    to_days,
    to_microseconds,
)

# Share of rows replaced with edge values (bounds, zero, empty strings, ...) when enabled
EDGE_RATE = 0.1
# Values near a column's usual values are drawn for about half of the rows, so that not every
# value is a huge number or a date centuries away
SMALL_SHARE = 0.5
_SMALL_INTERVALS = {
    "int": (0, 100),
    "float": (0, 100),
    "timedelta": (0, 86_400_000_000),
    "datetime": (to_microseconds(datetime(2020, 1, 1)), 10 * 365 * 86_400_000_000),
    "date": (to_days(date(2020, 1, 1)), 10 * 365),
}
# Strings are this much longer than their minimum length at most, unless MaxLen allows less
STRING_SPREAD = 20
# Longest string generated as an edge value, to keep memory bounded
MAX_EDGE_LENGTH = 10_000
# Columns with fewer distinct values than this draw unique values as a permutation of them all
ENUMERATE_LIMIT = 2**16
UNIQUE_CHUNK = 1024
MAX_UNIQUE_CHUNKS = 10_000
# Times rows rejected by a Custom validator are generated again before giving up
MAX_CHECK_ROUNDS = 50

_DTYPES = {"datetime": "datetime64[us]", "date": "datetime64[D]", "timedelta": "timedelta64[us]"}

# Purposes, each a separate random stream of a column
_VALUES, _SMALL, _MIX, _LENGTHS, _CODES, _EDGE_AT, _EDGE_PICK, _NULLS, _ORDER = range(9)

Streams = Callable[[int], np.random.Generator]
# Which values the column's checks reject, and what rejected them
Reject = Callable[[ColumnPlan, np.ndarray], "tuple[np.ndarray, str]"]


@dataclass(frozen=True)
class ColumnValues:
    """Generated values, and which rows are null (None when the column is not nullable).

    Integers are int64, temporal values numpy datetime64 / timedelta64 in microseconds (days
    for dates), and strings an object array of str.
    """

    values: np.ndarray
    nulls: np.ndarray | None


def generate_column(
    plan: ColumnPlan,
    rows: int,
    seed: int,
    index: int,
    null_rate: float,
    edges: bool,
    reject: Reject,
    pool: np.ndarray | None = None,
    redraw: int = 0,
) -> ColumnValues:
    """Generate ``rows`` values of column number ``index``.

    ``pool`` holds the accepted values drawn from ``plan.pool``: distinct and at least ``rows``
    of them for a unique column. ``redraw`` numbers the times the column's rows are generated
    again for constraints across columns, each from streams of its own.
    """
    again = [redraw] if redraw else []

    def streams(chunk: int) -> Callable[[int], Streams]:
        return lambda attempt: (
            lambda purpose: np.random.default_rng([seed, index, chunk, purpose, attempt, *again])
        )

    if pool is not None:
        if plan.unique:
            values = pool[:rows]
        else:
            values = pool[streams(0)(0)(_VALUES).integers(0, len(pool), rows)]
    elif plan.unique:
        values = _unique_values(plan, rows, streams, edges, reject)
    else:
        values = _accepted_values(plan, rows, streams(0), edges, reject)
    nulls = None
    if plan.nullable:
        nulls = streams(0)(0)(_NULLS).random(rows) < null_rate
        if plan.unique:
            # Nulls are duplicates of each other, so a unique column holds one at most
            nulls[np.cumsum(nulls) > 1] = False
    return ColumnValues(values, nulls)


def _accepted_values(
    plan: ColumnPlan, n: int, attempts: Callable[[int], Streams], edges: bool, reject: Reject
) -> np.ndarray:
    """Values the column's checks accept: rejected rows are drawn again, row by row.

    Each attempt draws all rows from its own streams, and only the rejected rows take the new
    values, so fewer rows still keep the leading rows.
    """
    values = _values(plan, n, attempts(0), edges)
    if not plan.checks or n == 0:
        return values
    for attempt in range(1, MAX_CHECK_ROUNDS + 1):
        rejected, reason = reject(plan, values)
        if not rejected.any():
            return values
        values[rejected] = _values(plan, n, attempts(attempt), edges)[rejected]
    rejected, reason = reject(plan, values)
    if rejected.any():
        raise InvalidArgument(
            f"column {plan.name!r}: {reason} still rejected generated values after "
            f"{MAX_CHECK_ROUNDS} attempts; pass overrides={{{plan.name!r}: ...}} with a "
            "hypothesis strategy for values it accepts"
        )
    return values


def _values(plan: ColumnPlan, n: int, rng: Streams, edges: bool) -> np.ndarray:
    if plan.choices is not None:
        choices = to_array(plan, list(plan.choices))
        return choices[rng(_VALUES).integers(0, len(choices), n)]
    if plan.kind == "bool":
        return rng(_VALUES).random(n) < 0.5
    if plan.kind in INTEGER_KINDS:
        values = _integers(plan, n, rng)
        edge_values = [plan.low, plan.high, plan.low + 1, plan.high - 1, 0]
    elif plan.kind == "float":
        values = _floats(plan, n, rng)
        edge_values = [plan.low, plan.high, 0.0, -0.0, -math.inf, math.inf, np.finfo(float).max]
        edge_values += [-np.finfo(float).max, 5e-324, -5e-324]
    else:
        values = _strings(plan, n, rng)
        edge_values = ["0" * plan.min_len]
        if plan.max_len is not None and plan.max_len <= MAX_EDGE_LENGTH:
            edge_values.append("z" * plan.max_len)
    if edges:
        candidates = to_array(plan, sorted({v for v in edge_values if _allowed(plan, v)}, key=str))
        at = rng(_EDGE_AT).random(n) < EDGE_RATE
        picks = rng(_EDGE_PICK).integers(0, len(candidates), n)
        values[at] = candidates[picks[at]]
    if plan.step > 1:
        # Down to a multiple of the step; low is one, so values stay within the bounds
        units = values.astype(np.int64)
        units = int(plan.low) + (units - int(plan.low)) // plan.step * plan.step
        values = units.astype(values.dtype)
    return values


def _allowed(plan: ColumnPlan, value: object) -> bool:
    if isinstance(value, str):
        return plan.max_len is None or len(value) <= plan.max_len
    return plan.low <= value <= plan.high  # type: ignore[operator]


def to_array(plan: ColumnPlan, values: list[Any]) -> np.ndarray:
    """Values in the column's unit as an array of the dtype the column is generated in."""
    if plan.kind in ("str", "object"):
        array = np.empty(len(values), dtype=object)
        array[:] = values
        return array
    if plan.kind in _DTYPES:
        return np.array(values, dtype=np.int64).astype(_DTYPES[plan.kind])
    dtype = {"int": np.int64, "float": np.float64, "bool": np.bool_}[plan.kind]
    return np.array(values, dtype=dtype)


def _small_interval(plan: ColumnPlan) -> tuple[float, float]:
    """Values near the kind's usual values, or near the nearest bound when those are excluded."""
    center, radius = _SMALL_INTERVALS[plan.kind]
    low, high = max(plan.low, center - radius), min(plan.high, center + radius)
    if low <= high:
        return low, high
    if center < plan.low:
        return plan.low, min(plan.high, plan.low + 2 * radius)
    return max(plan.low, plan.high - 2 * radius), plan.high


def _integers(plan: ColumnPlan, n: int, rng: Streams) -> np.ndarray:
    small_low, small_high = _small_interval(plan)
    wide = rng(_VALUES).integers(int(plan.low), int(plan.high), n, endpoint=True, dtype=np.int64)
    small = rng(_SMALL).integers(int(small_low), int(small_high), n, endpoint=True, dtype=np.int64)
    values = np.where(rng(_MIX).random(n) < SMALL_SHARE, small, wide)
    if plan.kind in _DTYPES:
        return values.astype(_DTYPES[plan.kind])
    return values


def _floats(plan: ColumnPlan, n: int, rng: Streams) -> np.ndarray:
    low, high = plan.low, plan.high
    if math.isfinite(low) and math.isfinite(high):
        u = rng(_VALUES).random(n)
        # Not low + (high - low) * u, whose difference overflows for bounds far apart
        wide = low * (1 - u) + high * u
    else:
        # Uniform over the floats themselves, which spreads values over every magnitude
        ordinals = rng(_VALUES).integers(
            float_ordinal(low), float_ordinal(high), n, endpoint=True, dtype=np.int64
        )
        wide = _floats_at(ordinals)
    small_low, small_high = _small_interval(plan)
    v = rng(_SMALL).random(n)
    small = small_low * (1 - v) + small_high * v
    values = np.where(rng(_MIX).random(n) < SMALL_SHARE, small, wide)
    # Rounding can step just past a bound
    return np.clip(values, low, high)


def _floats_at(ordinals: np.ndarray) -> np.ndarray:
    """The floats at the positions given by ``float_ordinal``."""
    return np.copysign(np.abs(ordinals).view(np.float64), ordinals)


def _strings(plan: ColumnPlan, n: int, rng: Streams) -> np.ndarray:
    width = plan.min_len + STRING_SPREAD
    if plan.max_len is not None:
        width = min(width, plan.max_len)
    if width == 0:
        return to_array(plan, [""] * n)
    lengths = rng(_LENGTHS).integers(plan.min_len, width, n, endpoint=True)
    # About half of the rows are printable ASCII, the others from the whole alphabet
    is_ascii = (rng(_MIX).random(n) < 0.5)[:, None]
    first = np.where(is_ascii, 0x20, 1).astype(np.uint32)
    count = np.where(is_ascii, 0x7F - 0x20, ALPHABET_SIZE).astype(np.uint32)
    # The modulo bias of 2**32 random bits is too small to matter here
    codes = first + rng(_CODES).integers(0, 2**32, (n, width), dtype=np.uint32) % count
    # Skip the surrogates, which are no characters
    codes[codes >= 0xD800] += 2048
    # Fixed-width numpy strings drop trailing NULs, which cuts each row to its length
    codes[np.arange(width) >= lengths[:, None]] = 0
    return np.ascontiguousarray(codes).view(f"<U{width}").ravel().astype(object)


def all_values(plan: ColumnPlan) -> np.ndarray:
    """Every value of a column with few of them (``plan.capacity``), in order."""
    order = np.arange(int(plan.capacity))
    if plan.choices is not None:
        return to_array(plan, list(plan.choices))
    if plan.kind == "bool":
        return np.array([False, True])
    if plan.kind == "float":
        return _floats_at(order + float_ordinal(plan.low))
    values = order * plan.step + int(plan.low)
    return values.astype(np.int64).astype(_DTYPES.get(plan.kind, np.int64))


def to_units(plan: ColumnPlan, values: np.ndarray) -> list[Any]:
    """Values of a column as Python values in the column's unit, as ``plan.choices`` holds."""
    if plan.kind in _DTYPES:
        return values.astype(np.int64).tolist()
    return values.tolist()


def _unique_values(
    plan: ColumnPlan,
    n: int,
    streams: Callable[[int], Callable[[int], Streams]],
    edges: bool,
    reject: Reject,
) -> np.ndarray:
    if (plan.choices is not None or plan.kind != "str") and plan.capacity <= ENUMERATE_LIMIT:
        # A permutation of every value, which does not depend on n
        return all_values(plan)[streams(0)(0)(_ORDER).permutation(int(plan.capacity))[:n]]
    # Fixed-size chunks keeping first occurrences, so that fewer rows keep the leading rows
    values = _values(plan, 0, streams(0)(0), edges)
    chunk = 0
    while len(values) < n:
        if chunk >= MAX_UNIQUE_CHUNKS:
            raise RuntimeError(f"column {plan.name!r}: could not generate {n} distinct values")
        # Enough chunks for the missing rows before deduplicating, which is the costly part
        missing = math.ceil((n - len(values)) / UNIQUE_CHUNK)
        chunks = [
            _accepted_values(plan, UNIQUE_CHUNK, streams(chunk + i), edges, reject)
            for i in range(missing)
        ]
        chunk += missing
        values = np.concatenate([values, *chunks])
        _, first = np.unique(values, return_index=True)
        values = values[np.sort(first)]
    return values[:n]


def later_duplicates(columns: list[ColumnValues]) -> np.ndarray:
    """Rows whose values in ``columns`` repeat an earlier row's, nulls being equal to nulls.

    Whether a row is one depends only on the rows before it, so fewer rows keep the leading
    rows.
    """
    rows = len(columns[0].values)
    codes = np.empty((rows, len(columns)), dtype=np.int64)
    for i, column in enumerate(columns):
        codes[:, i] = content_codes(column.values)
        if column.nulls is not None:
            codes[column.nulls, i] = -1
    duplicated = np.ones(rows, dtype=bool)
    if rows:
        _, first = np.unique(codes, axis=0, return_index=True)
        duplicated[first] = False
    return duplicated


def key_values(
    plans: list[ColumnPlan],
    column_values: list[np.ndarray],
    null_rates: list[float],
    rows: int,
    rng: np.random.Generator,
) -> list[ColumnValues]:
    """Distinct combinations of ``column_values``, the distinct values of each column of
    ``plans``, for a unique key with few of them.

    A nullable column with some nulls also takes null as one of its values, and one with only
    nulls takes null alone. The combinations come from a permutation of all of them, which does
    not depend on ``rows``.
    """
    options = []
    for plan, values, null_rate in zip(plans, column_values, null_rates):
        only_null = plan.nullable and null_rate >= 1
        options.append((values, 0 if only_null else len(values), plan.nullable and null_rate > 0))
    sizes = [count + null for _, count, null in options]
    combinations = rng.permutation(math.prod(sizes))[:rows]
    columns = []
    for (values, count, _), size, plan in zip(options, sizes, plans):
        combinations, picked = np.divmod(combinations, size)
        nulls = picked == count
        # Null rows keep a value of the column's dtype underneath
        picked[nulls] = 0
        columns.append(ColumnValues(values[picked], nulls if plan.nullable else None))
    return columns


def content_codes(values: np.ndarray) -> np.ndarray:
    """A code for each value, equal for values with equal content.

    Values of an override can be lists or dicts, which do not hash, or of several types, which
    do not sort, so those are compared by content instead.
    """
    try:
        return np.unique(values, return_inverse=True)[1].reshape(-1)
    except TypeError:
        codes: dict[Any, int] = {}
        return np.array(
            [codes.setdefault(content_key(v), len(codes)) for v in values], dtype=np.int64
        )


def distinct(values: np.ndarray) -> np.ndarray:
    """The first occurrence of each distinct value, in order."""
    _, first = np.unique(content_codes(values), return_index=True)
    return values[np.sort(first)]


def content_key(value: Any) -> Any:
    """A hashable stand-in for a value, equal for values with equal content.

    Other values are compared as Python compares them, as pandas and polars do when they look
    for duplicates: 1, 1.0 and True are the same value.
    """
    if isinstance(value, (list, tuple)) or (
        isinstance(value, np.ndarray) and value.dtype == object
    ):
        return (_LIST, tuple(content_key(v) for v in value))
    if isinstance(value, dict):
        return (_DICT, tuple(sorted((repr(k), content_key(v)) for k, v in value.items())))
    try:
        hash(value)
    except TypeError:
        return (_REPR, repr(value))
    return value


class _Tag:
    """Marks the stand-in of a list, dict or unhashable value, which no other value equals."""


_LIST, _DICT, _REPR = _Tag(), _Tag(), _Tag()
