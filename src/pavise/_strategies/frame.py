"""Generating a whole DataFrame: its columns, then the rows that break constraints across them
generated again.

Unique keys and DataFrame checks returning a bool per row are met row by row: the rows that
break them are generated again, a few times at most. A row's values in a later attempt depend
only on the row, so fewer rows keep the leading rows, as long as the checks look at each row on
its own. A check returning one bool for the whole DataFrame cannot say which rows to change, so
the whole DataFrame is generated again from another seed.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from hypothesis.errors import InvalidArgument

from pavise._strategies.build import (
    build_pandas,
    build_polars,
    reject_pandas,
    reject_polars,
    rejected_rows_pandas,
    rejected_rows_polars,
)
from pavise._strategies.generate import (
    ENUMERATE_LIMIT,
    ColumnValues,
    Reject,
    all_values,
    distinct,
    generate_column,
    key_values,
    later_duplicates,
    to_array,
)
from pavise._strategies.plan import ColumnPlan, FramePlan

_BUILDERS = {"pandas": build_pandas, "polars": build_polars}
_REJECTS: dict[str, Reject] = {"pandas": reject_pandas, "polars": reject_polars}
_ROW_CHECKS = {"pandas": rejected_rows_pandas, "polars": rejected_rows_polars}

# Times the rows breaking unique keys or row checks are generated again
MAX_REDRAWS = 200
# DataFrames generated, each from its own seed, until checks returning one bool pass
MAX_FRAMES = 10
# Values drawn at most for the pool of a column that is not unique
MAX_POOL_SIZE = 32


@dataclass(frozen=True)
class ColumnSettings:
    """What hypothesis draws for a column."""

    null_rate: float
    edges: bool
    pool: np.ndarray | None = None


def key_capacity(
    frame: FramePlan,
    key: Sequence[str],
    settings: dict[str, ColumnSettings] | None = None,
) -> float:
    """How many distinct combinations ``key`` has, nulls counting as one value.

    Nulls count when the column may have them: when it is nullable and, with ``settings``,
    gets some; a column with nulls in every row has nulls only. A pooled column has as many
    values as its pool, known only once it is drawn, and ``MAX_POOL_SIZE`` at most before.
    """
    capacity = 1.0
    for name in key:
        plan = frame.plan(name)
        values = plan.capacity
        pool = None if settings is None else settings[name].pool
        if pool is not None:
            values = len(distinct(pool))
        elif plan.pool is not None:
            values = min(values, MAX_POOL_SIZE)
        null_rate = 0.1 if settings is None else settings[name].null_rate
        if plan.nullable and null_rate >= 1:
            # Every row is null
            values = 0
        options = values + (plan.nullable and null_rate > 0)
        if options == 0:
            # An empty pool or an all-null column: no row at all, whatever the other columns
            return 0
        capacity *= options
    return capacity


def build_frame(
    frame: FramePlan,
    backend: str,
    rows: int,
    seed: int,
    settings: dict[str, ColumnSettings],
    absent: Collection[str] = (),
) -> Any:
    """A backend DataFrame of ``rows`` rows meeting every constraint of ``frame``.

    ``settings`` holds the settings of every column, and ``absent`` the columns left out.
    """
    present = [(i, plan) for i, plan in enumerate(frame.columns) if plan.name not in absent]
    reason = ""
    for attempt in range(MAX_FRAMES):
        frame_seed = seed if attempt == 0 else _seed(seed, attempt)
        df, failed = _build_once(frame, backend, rows, frame_seed, settings, present)
        if failed is None:
            return df
        reason = failed
    raise InvalidArgument(
        f"DataFrame check {reason!r} rejected {MAX_FRAMES} generated DataFrames in a row. A "
        "check returning a boolean Series, one value per row, lets only the rejected rows be "
        "generated again"
    )


def _seed(seed: int, attempt: int) -> int:
    return int(np.random.SeedSequence([seed, attempt]).generate_state(1)[0])


def _build_once(
    frame: FramePlan,
    backend: str,
    rows: int,
    seed: int,
    settings: dict[str, ColumnSettings],
    present: list[tuple[int, ColumnPlan]],
) -> tuple[Any, str | None]:
    """A DataFrame meeting the unique keys and row checks, and the name of a check returning one
    bool that rejects it, if any."""
    reject = _REJECTS[backend]

    def generate(index: int, plan: ColumnPlan, redraw: int = 0) -> ColumnValues:
        s = settings[plan.name]
        return generate_column(
            plan, rows, seed, index, s.null_rate, s.edges, reject, s.pool, redraw
        )

    names = {plan.name for _, plan in present}
    keys = [key for key in frame.keys if names.issuperset(key)]
    columns = {plan.name: generate(index, plan) for index, plan in present}
    # Columns that checks leave as they are: new values would break their uniqueness
    fixed = [plan.name for _, plan in present if plan.unique]
    enumerated_columns = set(fixed)
    for key in keys:
        # Enumerating a key over a column another enumeration set would overwrite that
        # column and bring back the other key's duplicates
        if enumerated_columns & set(key):
            continue
        enumerated = _enumerate_key(frame, key, rows, seed, settings)
        if enumerated is not None:
            columns.update(zip(key, enumerated))
            enumerated_columns.update(key)
            # A key over a pool has few combinations only because its pool is small, and one
            # over a column of nulls may have few only because that column has one value:
            # checks may still draw its rows again, as they did before it was enumerated
            if all(settings[name].pool is None for name in key) and not _few_only_for_nulls(
                frame, key, settings
            ):
                fixed += [name for name in key if name not in fixed]

    build = _BUILDERS[backend]
    redrawable = [(index, plan) for index, plan in present if not plan.unique]
    failed: list[tuple[str, str]] = []
    attempts = 0
    for redraw in range(1, MAX_REDRAWS + 2):
        df = build(rows, [(plan, columns[plan.name]) for _, plan in present])
        again: dict[str, np.ndarray] = {}
        failed = []
        frame_failure = None
        for key in keys:
            duplicated = later_duplicates([columns[name] for name in key])
            if duplicated.any():
                failed.append(("key", f"UniqueKeys {list(key)}"))
                # New values in a fixed column would break the key or column that fixed it
                movable = [name for name in key if name not in fixed] or list(key)
                for name in movable:
                    again[name] = again.get(name, False) | duplicated
        for check in frame.checks:
            rejected = _ROW_CHECKS[backend](df, check)
            if rejected is False:
                frame_failure = check.name
            elif isinstance(rejected, np.ndarray) and rejected.any():
                failed.append(("check", check.name))
                for _, plan in redrawable:
                    if plan.name not in fixed:
                        again[plan.name] = again.get(plan.name, False) | rejected
        if not failed:
            return df, frame_failure
        if redraw > MAX_REDRAWS or not again:
            # Without columns to generate again, more attempts would build the same DataFrame
            break
        attempts = redraw
        for index, plan in redrawable:
            if plan.name in again:
                rows_again = again[plan.name]
                new = generate(index, plan, redraw)
                values = columns[plan.name].values.copy()
                values[rows_again] = new.values[rows_again]
                nulls = columns[plan.name].nulls
                if nulls is not None:
                    assert new.nulls is not None
                    nulls = np.where(rows_again, new.nulls, nulls)
                columns[plan.name] = ColumnValues(values, nulls)
    kind, what = failed[0]
    after = f" after {attempts} attempts" if attempts else ""
    if kind == "key":
        message = f"{what} still had duplicate rows{after}"
    else:
        message = f"DataFrame check {what!r} still rejected rows{after}"
        if fixed:
            message += (
                "; it may depend on Unique columns or columns of a unique key with few "
                f"combinations, which are not generated again: {', '.join(map(repr, fixed))}"
            )
    raise InvalidArgument(
        f"{message}. Pass overrides with hypothesis strategies for values that meet it"
    )


def _enumerate_key(
    frame: FramePlan,
    key: Sequence[str],
    rows: int,
    seed: int,
    settings: dict[str, ColumnSettings],
) -> list[ColumnValues] | None:
    """Distinct values of a key with few combinations, or None to generate them at random.

    Random values would keep repeating each other near the number of combinations.
    """
    plans = [frame.plan(name) for name in key]
    pools = [settings[plan.name].pool for plan in plans]
    null_rates = [settings[plan.name].null_rate for plan in plans]
    only_nulls = [_only_nulls(plan, settings[plan.name]) for plan in plans]
    for plan, pool, only_null in zip(plans, pools, only_nulls):
        if only_null:
            # Checks are not run on nulls, and a column of nulls has one value whatever its kind
            continue
        if plan.pool is not None:
            if pool is None:
                return None
        elif plan.checks or (plan.kind == "str" and plan.choices is None):
            return None
    if not 0 < key_capacity(frame, key, settings) <= ENUMERATE_LIMIT:
        # A key with no combination has no row to fill
        return None
    # A pooled column's values are its drawn pool, which its checks already accepted
    values = [
        _null_placeholder(plan, pool)
        if only_null
        else distinct(pool)
        if pool is not None
        else all_values(plan)
        for plan, pool, only_null in zip(plans, pools, only_nulls)
    ]
    first = frame.columns.index(plans[0])
    rng = np.random.default_rng([seed, first, len(frame.columns)])
    return key_values(plans, values, null_rates, rows, rng)


def _null_placeholder(plan: ColumnPlan, pool: np.ndarray | None) -> np.ndarray:
    """One value of the column's dtype to put under the nulls of a column with only nulls."""
    if pool is not None and len(pool):
        return pool[:1]
    if plan.kind == "str" and plan.choices is None:
        return to_array(plan, [""])
    if plan.kind == "object":
        return to_array(plan, [None])
    return all_values(replace(plan, capacity=1))


def _only_nulls(plan: ColumnPlan, settings: ColumnSettings) -> bool:
    return plan.nullable and settings.null_rate >= 1


def _few_only_for_nulls(
    frame: FramePlan, key: Sequence[str], settings: dict[str, ColumnSettings]
) -> bool:
    """Whether ``key`` has few combinations only because some of its columns have nulls only.

    With values in those columns too, it would have too many to be enumerated.
    """
    with_values = {
        name: replace(settings[name], null_rate=min(settings[name].null_rate, 0.5)) for name in key
    }
    return key_capacity(frame, key, with_values) > ENUMERATE_LIMIT
