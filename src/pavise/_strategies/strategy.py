"""The hypothesis strategy, which draws only a few settings and generates the columns with numpy.

hypothesis draws the row count, a seed, and per column a null rate, whether to mix in edge
values and, for a NotRequiredColumn, whether to leave it out. All of them shrink towards
something simpler: fewer rows, no nulls, no edge values, every column present.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Collection, Mapping
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
from hypothesis import reject
from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument

from pavise._strategies.build import (
    accepted_as_is_pandas,
    accepted_as_is_polars,
    describe,
    reject_pandas,
    reject_polars,
)
from pavise._strategies.frame import MAX_POOL_SIZE, ColumnSettings, build_frame, key_capacity
from pavise._strategies.generate import (
    ENUMERATE_LIMIT,
    Reject,
    all_values,
    content_key,
    distinct,
    to_array,
    to_units,
)
from pavise._strategies.plan import (
    ColumnPlan,
    FramePlan,
    convert_value,
    no_value,
    plan_frame,
    within,
)

Backend = Literal["pandas", "polars"]

DEFAULT_MAX_ROWS = 1_000
# The first is where shrinking ends up
NULL_RATES = (0.0, 0.1, 0.5, 1.0)
# Rates leaving both nulls and values in a column
SOME_NULL_RATES = tuple(rate for rate in NULL_RATES if 0 < rate < 1)
BACKENDS = ("pandas", "polars")
_REJECTS: dict[str, Reject] = {"pandas": reject_pandas, "polars": reject_polars}
_ACCEPT_AS_IS = {"pandas": accepted_as_is_pandas, "polars": accepted_as_is_polars}
# hypothesis draws a few hundred values per example at most, and slowly near that
UNIQUE_POOL_LIMIT = 100
# Pools drawn again within one example before giving up on it
POOL_ATTEMPTS = 10
# Accepted values drawn in a row that are all already in a unique pool for it to stop, at least:
# its strategy may have fewer distinct values than rows, and every value drawn makes the example
# larger for hypothesis to replay and shrink. A pool stops after as many such values as it has
# when that is more, as a strategy with more values than the pool repeats them more by chance.
STALE_DRAWS = 5
# Distinct values a strategy must have given in one example, all rejected and none ever accepted
# before, for it to be reported as giving no accepted value. hypothesis starts with examples
# drawing the simplest values over and over, such as "" from st.text(), and a validator rejecting
# those says little about the strategy.
DISTINCT_REJECTED = 20


def dataframes(
    schema: type,
    backend: Backend,
    *,
    min_rows: int = 0,
    max_rows: int = DEFAULT_MAX_ROWS,
    overrides: Mapping[str, st.SearchStrategy[Any]] | None = None,
) -> st.SearchStrategy[Any]:
    """A strategy for validated DataFrames of ``schema`` with ``min_rows`` to ``max_rows`` rows.

    A column with ``Unique()``, or a unique key, holds as many rows as it has distinct values
    or combinations at most, so ``max_rows`` is lowered to that number. ``min_rows`` above it
    is rejected. A polars DataFrame without columns has no rows, so it is always empty.

    The values of a column in ``overrides``, or with a ``Regex``, come from a pool drawn from a
    hypothesis strategy. A unique such column holds 100 rows at most.

    Raises:
        InvalidArgument: if the bounds are invalid, or the schema has something that cannot be
            generated
    """
    _check_backend(backend)
    if min_rows < 0:
        raise InvalidArgument(f"min_rows={min_rows} must be at least 0")
    if max_rows < min_rows:
        raise InvalidArgument(f"max_rows={max_rows} must be at least min_rows={min_rows}")
    overridden = set(overrides or {})
    frame = _settle(plan_frame(schema, overrides, backend), backend)
    capacity = _row_capacity(frame, backend, min_rows)
    if capacity < max_rows:
        max_rows = int(capacity)
    plans = frame.columns
    # Columns whose pool has been accepted in some example: rejecting them later is bad luck, not
    # a bad override or Regex
    proven: set[str] = set()
    # Nullable columns of keys that hold min_rows only with null as one of their values: drawing
    # no nulls, or only nulls, for them would reject most examples
    no_nulls = {plan.name: ColumnSettings(0.0, False) for plan in plans}
    need_nulls = {
        name
        for key in frame.keys
        if key_capacity(frame, key, no_nulls) < min_rows
        for name in key
        if frame.plan(name).nullable
    }

    @st.composite
    def strategy(draw: st.DrawFn) -> Any:
        rows = draw(st.integers(min_rows, max_rows))
        seed = draw(st.integers(0, 2**32 - 1))
        drawn = [
            (
                draw(st.sampled_from(SOME_NULL_RATES if plan.name in need_nulls else NULL_RATES))
                if plan.nullable
                else 0.0,
                draw(st.booleans()),
            )
            for plan in plans
        ]
        # Shrinks towards every column present
        absent = {plan.name for plan in plans if plan.missing_ok and draw(st.booleans())}
        if backend == "polars" and rows > 0 and plans and len(absent) == len(plans):
            # A polars DataFrame without columns has no rows
            absent.discard(plans[-1].name)
        pools = {
            plan.name: _draw_pool(draw, plan, backend, rows, plan.name in overridden, proven)
            for plan in plans
            if plan.pool is not None and plan.name not in absent
        }
        # A unique column holds as many rows as its pool has distinct values
        rows = min(
            [rows] + [len(pools[plan.name]) for plan in plans if plan.unique and plan.name in pools]
        )
        settings = {
            plan.name: ColumnSettings(
                null_rate,
                edges,
                pools[plan.name][:rows]
                if plan.unique and plan.name in pools
                else pools.get(plan.name),
            )
            for plan, (null_rate, edges) in zip(plans, drawn)
        }
        # Pools, and columns without nulls, can leave fewer combinations for a unique key
        for key in frame.keys:
            if not absent & set(key):
                rows = min(rows, int(min(key_capacity(frame, key, settings), rows)))
        if rows < min_rows:
            reject()
        return _validated(
            schema, backend, build_frame(frame, backend, rows, seed, settings, absent)
        )

    return strategy()


def _draw_pool(
    draw: st.DrawFn,
    plan: ColumnPlan,
    backend: Backend,
    rows: int,
    overridden: bool,
    proven: set[str],
) -> np.ndarray:
    """Accepted values drawn from ``plan.pool``.

    A unique column gets up to ``rows`` distinct values, drawn a few at a time until
    ``STALE_DRAWS`` accepted values in a row, or as many as the pool has if more, bring no new
    one, as a strategy may have fewer distinct values than rows. Values the validators reject
    are left out.
    """
    assert plan.pool is not None
    target = rows if plan.unique else min(rows, 1)
    pool = to_array(plan, [])
    seen: dict[str, Any] = {}
    known: set[Any] = set()
    stale = 0
    # Validators check a few values at once, as checking them one by one is slow. While they
    # reject some, the batch doubles, so that a strategy they accept few values of is checked
    # a few times only, without drawing all the missing rows when the strategy has few values
    batch = STALE_DRAWS
    # A unique pool draws POOL_ATTEMPTS values per row at most
    attempts = POOL_ATTEMPTS * rows if plan.unique else POOL_ATTEMPTS
    while len(pool) < target and attempts > 0:
        if plan.unique:
            values = [draw(plan.pool) for _ in range(min(batch, rows - len(pool), attempts))]
            attempts -= len(values)
        else:
            values = draw(st.lists(plan.pool, min_size=1, max_size=MAX_POOL_SIZE))
            attempts -= 1
        accepted = _accepted_pool(plan, backend, values)
        pool = np.concatenate([pool, accepted])
        seen.update((repr(v), v) for v in values)
        if plan.unique:
            pool = distinct(pool)
            if len(accepted) < len(values):
                batch *= 2
            # Rejected values say nothing about the strategy running out: a validator may
            # accept few of its values
            for value in accepted.tolist():
                # By content, as override values can be lists or dicts, which do not hash
                key = content_key(value)
                stale = stale + 1 if key in known else 0
                known.add(key)
            if stale >= max(STALE_DRAWS, len(pool)):
                # No new values: the strategy has run out of distinct ones
                break
    if len(pool) >= target or (plan.unique and len(pool)):
        if len(pool):
            proven.add(plan.name)
        return pool
    if plan.name in proven or len(seen) < DISTINCT_REJECTED:
        reject()
    samples = list(seen)[:3]
    source = "its override" if overridden else "the strategy for its Regex"
    validators = ", ".join(describe(v) for v in plan.validators)
    if plan.kind == "object":
        # Values are also rejected for not fitting the column's type
        rejecter = (
            f"pavise's check of the column ({validators})"
            if validators
            else "pavise's check of the column's type"
        )
    else:
        rejecter = validators
    raise InvalidArgument(
        f"column {plan.name!r}: the values drawn from {source}, such as "
        f"{', '.join(samples)}, are all rejected by {rejecter}; pass "
        f"overrides={{{plan.name!r}: ...}} with a hypothesis strategy for values it accepts"
    )


def _accepted_pool(plan: ColumnPlan, backend: Backend, values: list[Any]) -> np.ndarray:
    if plan.kind == "object":
        # Kept as they are, but for dataclasses, which a struct column holds as dicts
        pool = to_array(plan, [_as_data(v) for v in values])
        if plan.unique:
            pool = distinct(pool)
        return pool[_ACCEPT_AS_IS[backend](plan, pool)] if len(pool) else pool
    converted = []
    for value in values:
        if plan.time_zone is not None and isinstance(value, datetime) and value.tzinfo is not None:
            # Values of a column in a time zone are generated as naive datetimes read as UTC
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        unit = convert_value(plan.kind, value)
        if unit is None:
            raise InvalidArgument(
                f"column {plan.name!r}: its override produced {value!r}, which a {plan.kind} "
                "column cannot hold"
            )
        if plan.step > 1:
            # A column in milliseconds or seconds holds whole units: finer ones are cut off
            unit = unit // plan.step * plan.step
        if within(plan, unit) and (plan.choices is None or unit in plan.choices):
            converted.append(unit)
    pool = to_array(plan, converted)
    if plan.checks and len(pool):
        rejected, _ = _REJECTS[backend](plan, pool)
        pool = pool[~rejected]
    return pool


def _as_data(value: Any) -> Any:
    """``value`` with dataclasses as dicts, also within lists and dicts."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, list):
        return [_as_data(v) for v in value]
    if isinstance(value, dict):
        return {k: _as_data(v) for k, v in value.items()}
    return value


def _settle(frame: FramePlan, backend: Backend) -> FramePlan:
    """Narrow down columns with few values to those their checks accept.

    Unique columns and the columns of unique keys then know how many rows they can hold, and
    choices need no drawing again.
    """
    in_keys = {name for key in frame.keys for name in key}
    settled = []
    for plan in frame.columns:
        few = plan.choices is not None or (
            (plan.unique or plan.name in in_keys)
            and plan.kind != "str"
            and plan.capacity <= ENUMERATE_LIMIT
        )
        if plan.checks and plan.pool is None and few:
            values = all_values(plan)
            rejected, _ = _REJECTS[backend](plan, values)
            choices = tuple(to_units(plan, values[~rejected]))
            if not choices:
                raise no_value(plan.name)
            plan = dataclasses.replace(plan, choices=choices, capacity=len(choices), checks=())
        settled.append(plan)
    return dataclasses.replace(frame, columns=tuple(settled))


def generate(
    schema: type,
    backend: Backend,
    rows: int,
    seed: int,
    *,
    null_rate: float = 0.1,
    edges: bool = False,
    absent: Collection[str] = (),
) -> Any:
    """A validated DataFrame of ``schema``, the same for the same arguments.

    ``absent`` names columns that may be missing (``NotRequiredColumn``) to leave out.
    """
    _check_backend(backend)
    if rows < 0:
        raise InvalidArgument(f"rows={rows} must be at least 0")
    frame = _settle(plan_frame(schema, None, backend), backend)
    for plan in frame.columns:
        if plan.pool is not None:
            raise InvalidArgument(
                f"column {plan.name!r} takes its values from a hypothesis strategy; "
                "use dataframes() instead"
            )
    optional = {plan.name for plan in frame.columns if plan.missing_ok}
    if not optional.issuperset(absent):
        raise InvalidArgument(
            f"absent={sorted(set(absent) - optional)} names columns that are not "
            "NotRequiredColumn columns of the schema"
        )
    if (
        backend == "polars"
        and rows > 0
        and frame.columns
        and len(set(absent)) == len(frame.columns)
    ):
        raise InvalidArgument(
            f"a polars DataFrame with every column absent has no rows, fewer than the {rows} "
            "rows asked for"
        )
    _row_capacity(frame, backend, rows, absent)
    settings = {plan.name: ColumnSettings(null_rate, edges) for plan in frame.columns}
    for key in frame.keys:
        # The null rate decides whether null is one of a key column's values
        combinations = key_capacity(frame, key, settings)
        if not set(absent) & set(key) and combinations < rows:
            raise InvalidArgument(
                f"UniqueKeys {list(key)} has only {int(combinations)} distinct combinations "
                f"with null_rate={null_rate}, fewer than the {rows} rows asked for"
            )
    return _validated(schema, backend, build_frame(frame, backend, rows, seed, settings, absent))


def _check_backend(backend: str) -> None:
    if backend not in BACKENDS:
        raise InvalidArgument(f"backend must be one of {list(BACKENDS)}, got {backend!r}")


def _row_capacity(
    frame: FramePlan, backend: Backend, min_rows: int, absent: Collection[str] = ()
) -> float:
    """The most rows the DataFrame can hold, which must be at least ``min_rows``.

    That is limited by unique columns and keys, except those with a column in ``absent``, and a
    polars DataFrame without columns has no rows.
    """
    plans = frame.columns
    if backend == "polars" and not plans and min_rows > 0:
        raise InvalidArgument(
            f"a polars DataFrame with no columns has no rows, fewer than the {min_rows} "
            "rows asked for"
        )
    capacity = 0 if backend == "polars" and not plans else math.inf
    for plan in plans:
        if not plan.unique or plan.name in absent:
            continue
        if plan.capacity < min_rows:
            raise InvalidArgument(
                f"column {plan.name!r} is Unique but has only {plan.capacity} distinct values, "
                f"fewer than the {min_rows} rows asked for"
            )
        capacity = min(capacity, plan.capacity)
        if plan.pool is not None:
            if min_rows > UNIQUE_POOL_LIMIT:
                raise InvalidArgument(
                    f"column {plan.name!r} is Unique and takes its values from a hypothesis "
                    f"strategy, which gives {UNIQUE_POOL_LIMIT} distinct values at most, fewer "
                    f"than the {min_rows} rows asked for"
                )
            capacity = min(capacity, UNIQUE_POOL_LIMIT)
    for key in frame.keys:
        if set(absent) & set(key):
            continue
        combinations = key_capacity(frame, key)
        if combinations < min_rows:
            pooled = [name for name in key if frame.plan(name).pool is not None]
            note = (
                f"; {', '.join(map(repr, pooled))} take their values from a pool of "
                f"{MAX_POOL_SIZE} values at most"
                if pooled
                else ""
            )
            raise InvalidArgument(
                f"UniqueKeys {list(key)} has only {int(combinations)} distinct combinations, "
                f"fewer than the {min_rows} rows asked for{note}"
            )
        capacity = min(capacity, combinations)
    return capacity


def _validated(schema: type, backend: Backend, df: Any) -> Any:
    # Validating costs about a millisecond per 10,000 rows, and makes sure no generated
    # DataFrame breaks the schema it was generated for
    if backend == "pandas":
        from pavise.pandas import DataFrame as PandasDataFrame

        return PandasDataFrame[schema](df)
    from pavise.polars import DataFrame as PolarsDataFrame

    return PolarsDataFrame[schema](df)
