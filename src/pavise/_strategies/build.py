"""Assembling generated columns into a pandas or polars DataFrame, and checking values the way
each backend validates them."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

from pavise._errors import ErrorCollector
from pavise._strategies.generate import ColumnValues
from pavise._strategies.plan import ColumnPlan
from pavise.validators import Custom, Regex


def describe(validator: Any) -> str:
    """A validator as written in a schema, for error messages."""
    if isinstance(validator, Custom):
        return f"Custom({validator.message!r})"
    if isinstance(validator, Regex):
        return f"Regex({validator.pattern!r})"
    return repr(validator)


def _pandas_series(plan: ColumnPlan, values: np.ndarray, nulls: np.ndarray | None) -> Any:
    import pandas as pd

    if plan.kind == "object":
        return pd.Series(
            _with_nulls(values, nulls),
            name=plan.name,
            dtype=object if plan.dtype is None else plan.dtype,
        )
    if plan.kind == "date" and plan.dtype is None:
        # datetime.date objects, as pavise gives an empty date column
        return pd.Series(
            _with_nulls(values.astype("datetime64[D]").astype(object), nulls),
            name=plan.name,
            dtype=object,
        )
    if plan.kind in ("datetime", "date"):
        # pandas' default unit, which is also what pavise gives an empty datetime column
        values = values.astype("datetime64[ns]")
    elif plan.kind == "timedelta":
        values = values.astype("timedelta64[ns]")
    if nulls is None:
        data = values
    elif plan.kind == "int":
        data = pd.arrays.IntegerArray(values, nulls)
    elif plan.kind == "bool":
        data = pd.arrays.BooleanArray(values, nulls)
    else:
        data = values.copy()
        data[nulls] = None
    # Strings come as object arrays, from which pandas infers its default string dtype
    series = pd.Series(data, name=plan.name)
    if plan.time_zone is not None:
        # Generated datetimes are naive, read as UTC
        series = series.dt.tz_localize("UTC").dt.tz_convert(plan.time_zone)
    if plan.dtype is not None:
        # Floats beyond single precision become infinities, without numpy warning of it
        with np.errstate(over="ignore"):
            series = series.astype(plan.dtype)
    return series


def build_pandas(rows: int, columns: list[tuple[ColumnPlan, ColumnValues]]) -> Any:
    import pandas as pd

    data = {
        plan.name: _pandas_series(plan, generated.values, generated.nulls)
        for plan, generated in columns
        if plan.index_level is None
    }
    df = pd.DataFrame(data, index=pd.RangeIndex(rows))
    levels = [(plan, generated) for plan, generated in columns if plan.index_level is not None]
    if levels:
        arrays = [
            pd.Index(_pandas_series(plan, generated.values, generated.nulls))
            for plan, generated in levels
        ]
        if levels[0][0].multi_index:
            df.index = pd.MultiIndex.from_arrays(arrays, names=[plan.label for plan, _ in levels])
        else:
            df.index = arrays[0].rename(levels[0][0].label)
    return df


def reject_pandas(plan: ColumnPlan, values: np.ndarray) -> tuple[np.ndarray, str]:
    from pavise._pandas.validator_impl import find_violation

    series = _pandas_series(plan, values, None)
    return _reject(plan, series, lambda v: find_violation(series, v, plan.name))


def _polars_series(plan: ColumnPlan, values: np.ndarray, nulls: np.ndarray | None) -> Any:
    import polars as pl

    if plan.kind == "object":
        data = _with_nulls(values, nulls)
        if plan.dtype is not None:
            return pl.Series(plan.name, data, dtype=plan.dtype)
        try:
            return pl.Series(plan.name, data)
        except (TypeError, pl.exceptions.PolarsError):
            # Values of several types, which only an object column holds
            return pl.Series(plan.name, data, dtype=pl.Object)
    dtype = pl.String if plan.kind == "str" else None
    series = pl.Series(plan.name, values, dtype=dtype)
    if nulls is not None and nulls.any():
        series = series.scatter(np.flatnonzero(nulls), None)
    if plan.time_zone is not None:
        # Generated datetimes are naive, read as UTC
        series = series.dt.replace_time_zone("UTC").dt.convert_time_zone(plan.time_zone)
    if plan.dtype is not None:
        series = series.cast(plan.dtype)
    return series


def build_polars(rows: int, columns: list[tuple[ColumnPlan, ColumnValues]]) -> Any:
    import polars as pl

    return pl.DataFrame(
        [_polars_series(plan, generated.values, generated.nulls) for plan, generated in columns]
    )


def reject_polars(plan: ColumnPlan, values: np.ndarray) -> tuple[np.ndarray, str]:
    import polars as pl

    from pavise._polars.validator_impl import find_violation

    series = _polars_series(plan, values, None)
    with warnings.catch_warnings():
        # polars suggests a native expression for every Custom function it maps; other
        # warnings, such as those of the function itself, are left to the user
        warnings.simplefilter("ignore", pl.exceptions.PolarsInefficientMapWarning)
        return _reject(plan, series, lambda v: find_violation(series, v, plan.name))


def _reject(plan: ColumnPlan, series: Any, find: Any) -> tuple[np.ndarray, str]:
    """Which values ``plan.checks`` reject, and the last check that rejected any."""
    rejected = np.zeros(len(series), dtype=bool)
    reason = ""
    for validator in plan.checks:
        violation = find(validator)
        if violation is not None:
            rejected |= np.asarray(violation.mask, dtype=bool)
            reason = describe(validator)
    return rejected, reason


def rejected_rows_pandas(df: Any, check: Any) -> np.ndarray | bool | None:
    """The rows a DataFrame check rejects, whether it passes when it returns one bool, or None
    when it returns something else, which validation reports."""
    import pandas as pd

    result = check.func(df)
    if isinstance(result, (bool, np.bool_)):
        return bool(result)
    if (
        isinstance(result, pd.Series)
        and pd.api.types.is_bool_dtype(result)
        and result.index.equals(df.index)
    ):
        # Null means the check could not be evaluated for the row, which counts as passing
        return ~result.fillna(True).to_numpy(dtype=bool)
    return None


def rejected_rows_polars(df: Any, check: Any) -> np.ndarray | bool | None:
    import polars as pl

    result = check.func(df)
    if isinstance(result, pl.Expr):
        result = df.select(result).to_series()
        # As validation does: an aggregation such as pl.col("a").sum() >= 0 is one value for
        # the whole DataFrame, and null passes
        if result.len() == 1 and len(df) != 1:
            value = result.item()
            if value is None:
                return True
            return value if isinstance(value, bool) else None
    if isinstance(result, bool):
        return result
    if isinstance(result, pl.Series) and result.dtype == pl.Boolean and len(result) == len(df):
        return ~result.fill_null(True).to_numpy().astype(bool)
    return None


def _with_nulls(values: np.ndarray, nulls: np.ndarray | None) -> list[Any]:
    """The values of an "object" column as a list, with None in null rows."""
    data = list(values)
    if nulls is not None:
        for i in np.flatnonzero(nulls):
            data[i] = None
    return data


def accepted_as_is_pandas(plan: ColumnPlan, values: np.ndarray) -> np.ndarray:
    """Which values of an "object" column pavise accepts in it."""
    import pandas as pd

    from pavise._pandas.validation import _check_column_type

    schema, column = plan.source

    def check(subset: np.ndarray) -> None:
        df = pd.DataFrame({plan.name: _pandas_series(plan, subset, None)})
        _check_column_type(df, plan.name, column, schema, False, ErrorCollector())

    return _accepted_as_is(values, check)


def accepted_as_is_polars(plan: ColumnPlan, values: np.ndarray) -> np.ndarray:
    import polars as pl

    from pavise._polars.validation import _check_column_type

    schema, column = plan.source

    def check(subset: np.ndarray) -> None:
        df = pl.DataFrame([_polars_series(plan, subset, None)])
        _check_column_type(df, plan.name, column, schema, False, frozenset(), ErrorCollector())

    return _accepted_as_is(values, check)


def _accepted_as_is(values: np.ndarray, check: Callable[[np.ndarray], None]) -> np.ndarray:
    """Check all values at once, and one by one only when some fail."""
    if _passes(check, values):
        return np.ones(len(values), dtype=bool)
    return np.array([_passes(check, values[i : i + 1]) for i in range(len(values))], dtype=bool)


def _passes(check: Callable[[np.ndarray], None], values: np.ndarray) -> bool:
    try:
        check(values)
    # A value the column cannot hold fails while the column is built, with whatever pandas,
    # polars or pyarrow raise for it, and one pavise rejects with ValidationError
    except Exception:
        return False
    return True
