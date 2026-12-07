"""Bounds of another kind than the column, and numpy temporal bounds, read alike on both backends.

https://github.com/kitagry/pavise/issues/176
"""

from dataclasses import make_dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame as PandasDataFrame
from pavise.polars import DataFrame as PolarsDataFrame
from pavise.validators import Ge, Gt, Le, Lt, Range

# typing looks Annotated up by equality, and numpy < 2 warns when such a lookup compares a
# datetime64 bound with a bound of another type
pytestmark = pytest.mark.filterwarnings("ignore:elementwise comparison failed:DeprecationWarning")

# Bound does not name numpy's datetime64 and timedelta64, which pavise accepts at runtime
datetime64: Any = np.datetime64
timedelta64: Any = np.timedelta64

# (schema type, pandas values, polars values)
COLUMNS: dict[str, tuple[Any, Any, Any]] = {
    "float": (float, pd.Series([5.0]), pl.Series([5.0])),
    "int": (int, pd.Series([5]), pl.Series([5])),
    "int8": (int, pd.Series([5], dtype="int8"), pl.Series([5], dtype=pl.Int8)),
    "timedelta": (
        timedelta,
        pd.Series([timedelta(microseconds=1)]),
        pl.Series([timedelta(microseconds=1)]),
    ),
    "datetime": (
        datetime,
        pd.Series([datetime(2024, 1, 1, 0, 0, 0, 1)]),
        pl.Series([datetime(2024, 1, 1, 0, 0, 0, 1)]),
    ),
    "datetime-ns": (
        datetime,
        pd.Series([datetime64("2024-01-01T00:00:00.000000001")]),
        pl.Series([datetime(2024, 1, 1)]).cast(pl.Datetime("ns")) + pl.duration(nanoseconds=1),
    ),
    "aware-datetime": (
        datetime,
        pd.Series([datetime(2024, 1, 1, tzinfo=UTC)]),
        pl.Series([datetime(2024, 1, 1, tzinfo=UTC)]),
    ),
    "date": (date, pd.Series([datetime(2024, 1, 1)]), pl.Series([date(2024, 1, 1)])),
    "before-epoch": (
        datetime,
        pd.Series([datetime(1969, 12, 31, 23, 59, 59, 999999)]),
        pl.Series([datetime(1969, 12, 31, 23, 59, 59, 999999)]),
    ),
    # Within the 106 days around the epoch that numpy's picosecond instants span
    "near-epoch": (
        datetime,
        pd.Series([datetime(1970, 1, 1, 0, 0, 5)]),
        pl.Series([datetime(1970, 1, 1, 0, 0, 5)]),
    ),
}


def _frames(column: str) -> tuple[Any, pd.DataFrame, pl.DataFrame]:
    kind, pandas_values, polars_values = COLUMNS[column]
    if isinstance(polars_values, pl.Expr):
        polars_frame = pl.select(v=polars_values)
    else:
        polars_frame = pl.DataFrame({"v": polars_values})
    return kind, pd.DataFrame({"v": pandas_values}), polars_frame


def _check(column: str, bound: Any, expected: str) -> None:
    kind, pandas_frame, polars_frame = _frames(column)
    # A class per case: typing caches Annotated by equality, and
    # Le(timedelta64(10)) == Le(10)
    schema = make_dataclass(f"Schema_{column}_{id(bound)}", [("v", Annotated[kind, bound])])
    backends: list[tuple[Any, Any]] = [
        (PandasDataFrame, pandas_frame),
        (PolarsDataFrame, polars_frame),
    ]
    for frame, df in backends:
        if expected == "valid":
            frame[schema](df)
        elif expected == "invalid":
            with pytest.raises(ValidationError, match="v.*values must be"):
                frame[schema](df)
        else:
            with pytest.raises(ValidationError, match="v.*cannot be compared"):
                frame[schema](df)


@pytest.mark.parametrize("column", ["float", "int", "int8"])
@pytest.mark.parametrize(
    "bound",
    [
        pytest.param(Le(timedelta64(10, "ns")), id="timedelta64"),
        # Counts the int8 column cannot hold, in a unit int() cannot read and in one it can
        pytest.param(Le(timedelta64(1000, "s")), id="timedelta64-seconds"),
        pytest.param(Le(timedelta64(1000, "ns")), id="timedelta64-beyond-int8"),
        pytest.param(Le(timedelta(seconds=1)), id="timedelta"),
        pytest.param(Le(datetime(2024, 1, 1)), id="datetime"),
        pytest.param(Le(date(2024, 1, 1)), id="date"),
        pytest.param(Le(datetime64("2024-01-01")), id="datetime64"),
    ],
)
def test_temporal_bounds_cannot_be_compared_with_numbers(column: str, bound: Any) -> None:
    _check(column, bound, "cannot")


@pytest.mark.parametrize(
    "bound",
    [
        pytest.param(Le(datetime(2024, 1, 1)), id="datetime"),
        pytest.param(Le(date(2024, 1, 1)), id="date"),
        pytest.param(Le(datetime64("2024-01-01")), id="datetime64"),
    ],
)
def test_instants_cannot_be_compared_with_durations(bound: Any) -> None:
    _check("timedelta", bound, "cannot")


@pytest.mark.parametrize(
    ("column", "bound", "expected"),
    [
        # The column holds 1 microsecond, or 2024-01-01 00:00:00.000001
        pytest.param("timedelta", Le(timedelta64(1, "us")), "valid", id="duration-equal"),
        pytest.param("timedelta", Lt(timedelta64(1, "us")), "invalid", id="duration-strict"),
        pytest.param("timedelta", Ge(timedelta64(999, "ns")), "valid", id="duration-finer"),
        pytest.param("timedelta", Le(timedelta64(999, "ns")), "invalid", id="duration-finer-le"),
        pytest.param("timedelta", Le(timedelta64(1001, "ns")), "valid", id="duration-finer-up"),
        pytest.param("timedelta", Gt(timedelta64(1001, "ns")), "invalid", id="duration-gt"),
        pytest.param("timedelta", Le(timedelta64(1, "s")), "valid", id="duration-coarser"),
        pytest.param("timedelta", Ge(timedelta64(1, "W")), "invalid", id="duration-weeks"),
        pytest.param("datetime", Ge(datetime64("2024-01-01T00:00:00.000001")), "valid", id="equal"),
        pytest.param(
            "datetime", Gt(datetime64("2024-01-01T00:00:00.000001")), "invalid", id="strict"
        ),
        pytest.param(
            "datetime", Le(datetime64("2024-01-01T00:00:00.000000999")), "invalid", id="ns-le"
        ),
        pytest.param(
            "datetime", Le(datetime64("2024-01-01T00:00:00.000001001")), "valid", id="ns-up"
        ),
        pytest.param(
            "datetime", Ge(datetime64("2024-01-01T00:00:00.000000999")), "valid", id="ns-ge"
        ),
        pytest.param("datetime", Ge(datetime64("2024-01")), "valid", id="months"),
        pytest.param("datetime", Lt(datetime64("2024")), "invalid", id="years"),
        pytest.param(
            "datetime-ns",
            Range(datetime64("2024-01-01T00:00:00.000000001"), datetime64("2025")),
            "valid",
            id="ns-column",
        ),
        pytest.param(
            "datetime-ns", Le(datetime64("2024-01-01T00:00:00")), "invalid", id="ns-column-le"
        ),
        pytest.param("date", Le(datetime64("2024-01-01")), "valid", id="date"),
        pytest.param("date", Lt(datetime64("2024-01-01")), "invalid", id="date-strict"),
        pytest.param("date", Le(datetime64("2024-01-01T12")), "valid", id="date-hours"),
        pytest.param("date", Ge(datetime64("2023-12-31T23")), "valid", id="date-hours-ge"),
        pytest.param("date", Ge(datetime64("2024-01-01T01")), "invalid", id="date-after"),
        # Counts below the epoch are negative, and still rounded towards the right side
        pytest.param(
            "before-epoch",
            Le(datetime64("1969-12-31T23:59:59.999999500")),
            "valid",
            id="before-epoch-le",
        ),
        pytest.param(
            "before-epoch",
            Ge(datetime64("1969-12-31T23:59:59.999999500")),
            "invalid",
            id="before-epoch-ge",
        ),
        pytest.param(
            "before-epoch",
            Ge(datetime64("1969-12-31T23:59:59.999998500")),
            "valid",
            id="before-epoch-ge-below",
        ),
        # Beyond the 64-bit counts of nanoseconds
        pytest.param("datetime-ns", Le(datetime64("2300-01-01")), "valid", id="ns-beyond"),
        pytest.param("datetime-ns", Ge(datetime64("1500-01-01")), "valid", id="ns-before"),
        pytest.param("datetime-ns", Ge(datetime64("2300-01-01")), "invalid", id="ns-beyond-ge"),
        pytest.param("datetime", Le(datetime64("2300-01-01")), "valid", id="beyond-ns-range"),
        pytest.param("datetime", Ge(datetime64("1500-01-01")), "valid", id="before-ns-range"),
        # Finer than nanoseconds, which pandas misreads or refuses unless rounded first
        pytest.param("timedelta", Le(timedelta64(10**6, "ps")), "valid", id="ps-duration"),
        pytest.param("timedelta", Lt(timedelta64(10**6, "ps")), "invalid", id="ps-duration-lt"),
        pytest.param("timedelta", Le(timedelta64(10**6 - 1, "ps")), "invalid", id="ps-below"),
        pytest.param("timedelta", Ge(timedelta64(10**9 - 1, "fs")), "valid", id="fs-duration"),
        pytest.param("timedelta", Le(timedelta64(-1, "as")), "invalid", id="as-duration"),
        pytest.param("near-epoch", Ge(datetime64(5 * 10**12, "ps")), "valid", id="ps-instant"),
        pytest.param("near-epoch", Gt(datetime64(5 * 10**12, "ps")), "invalid", id="ps-gt"),
        pytest.param(
            "near-epoch", Le(datetime64(5 * 10**12 - 1, "ps")), "invalid", id="ps-instant-le"
        ),
    ],
)
def test_numpy_temporal_bounds_compare_exactly_with_temporal_columns(
    column: str, bound: Any, expected: str
) -> None:
    _check(column, bound, expected)


@pytest.mark.parametrize(
    "bound",
    [
        pytest.param(Le(timedelta64(1, "M")), id="months"),
    ],
)
def test_numpy_durations_without_a_length_cannot_be_compared(bound: Any) -> None:
    _check("timedelta", bound, "cannot")


@pytest.mark.parametrize(
    "bound",
    [
        pytest.param(Le(datetime64(2**40, "D")), id="after"),
        pytest.param(Ge(datetime64(-(2**40), "D")), id="before"),
    ],
)
def test_numpy_dates_beyond_the_date_range_compare(bound: Any) -> None:
    # polars stores dates as Int32 days, which cannot hold these
    _check("date", bound, "valid")


def test_naive_numpy_datetime_cannot_be_compared_with_aware_datetimes() -> None:
    _check("aware-datetime", Le(datetime64("2024-01-01")), "cannot")


@pytest.mark.parametrize("column", ["float", "int", "timedelta", "datetime", "date"])
def test_bounds_of_the_column_kind_still_compare(column: str) -> None:
    bounds = {
        "float": Le(5.0),
        "int": Le(5),
        "timedelta": Le(timedelta(microseconds=1)),
        "datetime": Le(datetime(2024, 1, 1, 0, 0, 0, 1)),
        "date": Le(date(2024, 1, 1)),
    }
    _check(column, bounds[column], "valid")
