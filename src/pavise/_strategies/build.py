"""Assembling generated columns into a pandas or polars DataFrame."""

from __future__ import annotations

from typing import Any

import numpy as np

from pavise._strategies.generate import ColumnValues
from pavise._strategies.plan import ColumnPlan


def build_pandas(rows: int, columns: list[tuple[ColumnPlan, ColumnValues]]) -> Any:
    import pandas as pd

    data = {}
    for plan, generated in columns:
        values, nulls = generated.values, generated.nulls
        if plan.kind in ("datetime", "date"):
            # pandas' default unit, which is also what pavise gives an empty date column
            values = values.astype("datetime64[ns]")
        elif plan.kind == "timedelta":
            values = values.astype("timedelta64[ns]")
        if nulls is None:
            data[plan.name] = values
        elif plan.kind == "int":
            data[plan.name] = pd.arrays.IntegerArray(values, nulls)
        elif plan.kind == "bool":
            data[plan.name] = pd.arrays.BooleanArray(values, nulls)
        else:
            values = values.copy()
            values[nulls] = None
            data[plan.name] = values
    # Strings come as object arrays, from which pandas infers its default string dtype
    return pd.DataFrame(data, index=pd.RangeIndex(rows))


def build_polars(rows: int, columns: list[tuple[ColumnPlan, ColumnValues]]) -> Any:
    import polars as pl

    series = []
    for plan, generated in columns:
        dtype = pl.String if plan.kind == "str" else None
        s = pl.Series(plan.name, generated.values, dtype=dtype)
        if generated.nulls is not None and generated.nulls.any():
            s = s.scatter(np.flatnonzero(generated.nulls), None)
        series.append(s)
    return pl.DataFrame(series)
