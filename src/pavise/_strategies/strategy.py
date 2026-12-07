"""The hypothesis strategy, which draws only a few settings and generates the columns with numpy.

hypothesis draws the row count, a seed, and per column a null rate and whether to mix in edge
values. All of them shrink towards something simpler: fewer rows, no nulls, no edge values.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
from hypothesis import reject
from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument

from pavise._strategies.build import (
    build_pandas,
    build_polars,
    describe,
    reject_pandas,
    reject_polars,
)
from pavise._strategies.generate import (
    ENUMERATE_LIMIT,
    Reject,
    all_values,
    generate_column,
    to_array,
    to_units,
)
from pavise._strategies.plan import ColumnPlan, convert_value, no_value, plan_columns, within

Backend = Literal["pandas", "polars"]

DEFAULT_MAX_ROWS = 1_000
# The first is where shrinking ends up
NULL_RATES = (0.0, 0.1, 0.5, 1.0)
_BUILDERS = {"pandas": build_pandas, "polars": build_polars}
_REJECTS: dict[str, Reject] = {"pandas": reject_pandas, "polars": reject_polars}
# hypothesis draws a few hundred values per example at most, and slowly near that
UNIQUE_POOL_LIMIT = 100
MAX_POOL_SIZE = 32
# Pools drawn again within one example before giving up on it, and examples whose pools are all
# rejected before an override or Regex is reported as never giving an accepted value
POOL_ATTEMPTS = 10


def dataframes(
    schema: type,
    backend: Backend,
    *,
    min_rows: int = 0,
    max_rows: int = DEFAULT_MAX_ROWS,
    overrides: Mapping[str, st.SearchStrategy[Any]] | None = None,
) -> st.SearchStrategy[Any]:
    """A strategy for validated DataFrames of ``schema`` with ``min_rows`` to ``max_rows`` rows.

    A column with ``Unique()`` holds as many rows as it has distinct values at most, so
    ``max_rows`` is lowered to that number. ``min_rows`` above it is rejected. A polars
    DataFrame without columns has no rows, so it is always empty.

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
    plans = _settle(plan_columns(schema, overrides), backend)
    capacity = _row_capacity(plans, backend, min_rows)
    if capacity < max_rows:
        max_rows = int(capacity)
    # Examples in which each column's pool was rejected, as long as none was ever accepted, to
    # tell a bad override from bad luck
    unproven = {plan.name: 0 for plan in plans if plan.pool is not None}

    @st.composite
    def strategy(draw: st.DrawFn) -> Any:
        rows = draw(st.integers(min_rows, max_rows))
        seed = draw(st.integers(0, 2**32 - 1))
        settings = [
            (draw(st.sampled_from(NULL_RATES)) if plan.nullable else 0.0, draw(st.booleans()))
            for plan in plans
        ]
        pools = [
            None
            if plan.pool is None
            else _draw_pool(draw, plan, backend, rows, plan.name in overridden, unproven)
            for plan in plans
        ]
        # A unique column holds as many rows as its pool has distinct values
        rows = min(
            [rows]
            + [len(pool) for plan, pool in zip(plans, pools) if plan.unique and pool is not None]
        )
        if rows < min_rows:
            reject()
        pools = [
            pool[:rows] if plan.unique and pool is not None else pool
            for plan, pool in zip(plans, pools)
        ]
        return _build(schema, backend, plans, rows, seed, settings, pools)

    return strategy()


def _draw_pool(
    draw: st.DrawFn,
    plan: ColumnPlan,
    backend: Backend,
    rows: int,
    overridden: bool,
    unproven: dict[str, int],
) -> np.ndarray:
    """Accepted values drawn from ``plan.pool``.

    A unique column gets up to ``rows`` distinct values, drawn one by one until no more new ones
    come, as a strategy may have fewer distinct values than rows. Values the validators reject
    are left out.
    """
    assert plan.pool is not None
    target = rows if plan.unique else 1
    pool = to_array(plan, [])
    samples: list[Any] = []
    for _ in range(POOL_ATTEMPTS):
        if len(pool) >= target:
            break
        if plan.unique:
            values = [draw(plan.pool) for _ in range(rows - len(pool))]
        else:
            values = draw(st.lists(plan.pool, min_size=1, max_size=MAX_POOL_SIZE))
        drawn = len(pool)
        pool = np.concatenate([pool, _accepted_pool(plan, backend, values)])
        if plan.unique:
            _, first = np.unique(pool, return_index=True)
            pool = pool[np.sort(first)]
        samples = list(dict.fromkeys([*samples, *values]))[:3]
        if plan.unique and len(pool) and len(pool) - drawn < len(values) / 10:
            # Few new values: the strategy is running out of distinct ones
            break
    if len(pool) >= target or (plan.unique and len(pool)):
        unproven.pop(plan.name, None)
        return pool
    if len(pool) or plan.name not in unproven:
        reject()
    unproven[plan.name] += 1
    if unproven[plan.name] < POOL_ATTEMPTS:
        # hypothesis first tries the simplest example, which draws the simplest value every time,
        # such as "" from st.text(): a validator rejecting it says little about the strategy
        reject()
    source = "its override" if overridden else "the strategy for its Regex"
    validators = ", ".join(describe(v) for v in plan.validators)
    raise InvalidArgument(
        f"column {plan.name!r}: the values drawn from {source}, such as "
        f"{', '.join(map(repr, samples))}, are all rejected by {validators}; pass "
        f"overrides={{{plan.name!r}: ...}} with a hypothesis strategy for values it accepts"
    )


def _accepted_pool(plan: ColumnPlan, backend: Backend, values: list[Any]) -> np.ndarray:
    converted = []
    for value in values:
        unit = convert_value(plan.kind, value)
        if unit is None:
            raise InvalidArgument(
                f"column {plan.name!r}: its override produced {value!r}, which a {plan.kind} "
                "column cannot hold"
            )
        if within(plan, unit) and (plan.choices is None or unit in plan.choices):
            converted.append(unit)
    if plan.unique:
        converted = list(dict.fromkeys(converted))
    pool = to_array(plan, converted)
    if plan.checks and len(pool):
        rejected, _ = _REJECTS[backend](plan, pool)
        pool = pool[~rejected]
    return pool


def _settle(plans: list[ColumnPlan], backend: Backend) -> list[ColumnPlan]:
    """Narrow down columns with few values to those their checks accept.

    Unique columns then know how many rows they can hold, and choices need no drawing again.
    """
    settled = []
    for plan in plans:
        few = plan.choices is not None or (
            plan.unique and plan.kind != "str" and plan.capacity <= ENUMERATE_LIMIT
        )
        if plan.checks and plan.pool is None and few:
            values = all_values(plan)
            rejected, _ = _REJECTS[backend](plan, values)
            choices = tuple(to_units(plan, values[~rejected]))
            if not choices:
                raise no_value(plan.name)
            plan = dataclasses.replace(plan, choices=choices, capacity=len(choices), checks=())
        settled.append(plan)
    return settled


def generate(
    schema: type,
    backend: Backend,
    rows: int,
    seed: int,
    *,
    null_rate: float = 0.1,
    edges: bool = False,
) -> Any:
    """A validated DataFrame of ``schema``, the same for the same arguments."""
    _check_backend(backend)
    if rows < 0:
        raise InvalidArgument(f"rows={rows} must be at least 0")
    plans = _settle(plan_columns(schema), backend)
    for plan in plans:
        if plan.pool is not None:
            raise InvalidArgument(
                f"column {plan.name!r} takes its values from a hypothesis strategy; "
                "use dataframes() instead"
            )
    _row_capacity(plans, backend, rows)
    settings = [(null_rate, edges)] * len(plans)
    return _build(schema, backend, plans, rows, seed, settings, [None] * len(plans))


def _check_backend(backend: str) -> None:
    if backend not in _BUILDERS:
        raise InvalidArgument(f"backend must be one of {list(_BUILDERS)}, got {backend!r}")


def _row_capacity(plans: list[ColumnPlan], backend: Backend, min_rows: int) -> float:
    """The most rows the DataFrame can hold, which must be at least ``min_rows``.

    That is limited by unique columns, and a polars DataFrame without columns has no rows.
    """
    if backend == "polars" and not plans and min_rows > 0:
        raise InvalidArgument(
            f"a polars DataFrame with no columns has no rows, fewer than the {min_rows} "
            "rows asked for"
        )
    capacity = 0 if backend == "polars" and not plans else math.inf
    for plan in plans:
        if not plan.unique:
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
    return capacity


def _build(
    schema: type,
    backend: Backend,
    plans: list[ColumnPlan],
    rows: int,
    seed: int,
    settings: list[tuple[float, bool]],
    pools: list[np.ndarray | None],
) -> Any:
    reject_values = _REJECTS[backend]
    columns = [
        (plan, generate_column(plan, rows, seed, index, null_rate, edges, reject_values, pool))
        for index, (plan, (null_rate, edges), pool) in enumerate(zip(plans, settings, pools))
    ]
    df = _BUILDERS[backend](rows, columns)
    # Validating costs about a millisecond per 10,000 rows, and makes sure no generated
    # DataFrame breaks the schema it was generated for
    if backend == "pandas":
        from pavise.pandas import DataFrame as PandasDataFrame

        return PandasDataFrame[schema](df)
    from pavise.polars import DataFrame as PolarsDataFrame

    return PolarsDataFrame[schema](df)
