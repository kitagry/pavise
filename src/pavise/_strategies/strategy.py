"""The hypothesis strategy, which draws only a few settings and generates the columns with numpy.

hypothesis draws the row count, a seed, and per column a null rate and whether to mix in edge
values. All of them shrink towards something simpler: fewer rows, no nulls, no edge values.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument

from pavise._strategies.build import build_pandas, build_polars
from pavise._strategies.generate import generate_column
from pavise._strategies.plan import ColumnPlan, plan_columns

Backend = Literal["pandas", "polars"]

DEFAULT_MAX_ROWS = 1_000
# The first is where shrinking ends up
NULL_RATES = (0.0, 0.1, 0.5, 1.0)
_BUILDERS = {"pandas": build_pandas, "polars": build_polars}


def dataframes(
    schema: type,
    backend: Backend,
    *,
    min_rows: int = 0,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> st.SearchStrategy[Any]:
    """A strategy for validated DataFrames of ``schema`` with ``min_rows`` to ``max_rows`` rows.

    A column with ``Unique()`` holds as many rows as it has distinct values at most, so
    ``max_rows`` is lowered to that number. ``min_rows`` above it is rejected. A polars
    DataFrame without columns has no rows, so it is always empty.

    Raises:
        InvalidArgument: if the bounds are invalid, or the schema has something that cannot be
            generated
    """
    _check_backend(backend)
    if min_rows < 0:
        raise InvalidArgument(f"min_rows={min_rows} must be at least 0")
    if max_rows < min_rows:
        raise InvalidArgument(f"max_rows={max_rows} must be at least min_rows={min_rows}")
    plans = plan_columns(schema)
    capacity = _row_capacity(plans, backend, min_rows)
    if capacity < max_rows:
        max_rows = int(capacity)

    @st.composite
    def strategy(draw: st.DrawFn) -> Any:
        rows = draw(st.integers(min_rows, max_rows))
        seed = draw(st.integers(0, 2**32 - 1))
        settings = [
            (draw(st.sampled_from(NULL_RATES)) if plan.nullable else 0.0, draw(st.booleans()))
            for plan in plans
        ]
        return _build(schema, backend, plans, rows, seed, settings)

    return strategy()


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
    plans = plan_columns(schema)
    _row_capacity(plans, backend, rows)
    return _build(schema, backend, plans, rows, seed, [(null_rate, edges)] * len(plans))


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
    return capacity


def _build(
    schema: type,
    backend: Backend,
    plans: list[ColumnPlan],
    rows: int,
    seed: int,
    settings: list[tuple[float, bool]],
) -> Any:
    columns = [
        (plan, generate_column(plan, rows, seed, index, null_rate, edges))
        for index, (plan, (null_rate, edges)) in enumerate(zip(plans, settings))
    ]
    df = _BUILDERS[backend](rows, columns)
    # Validating costs about a millisecond per 10,000 rows, and makes sure no generated
    # DataFrame breaks the schema it was generated for
    if backend == "pandas":
        from pavise.pandas import DataFrame as PandasDataFrame

        return PandasDataFrame[schema](df)
    from pavise.polars import DataFrame as PolarsDataFrame

    return PolarsDataFrame[schema](df)
