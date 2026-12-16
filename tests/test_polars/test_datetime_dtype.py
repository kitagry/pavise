"""Tests for which polars dtypes a datetime column accepts."""

from datetime import datetime, timedelta
from typing import Protocol, TypedDict

import polars as pl
import pytest

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, LazyFrame


class Stamped(Protocol):
    at: datetime


class Event(TypedDict):
    at: datetime


class Nested(Protocol):
    event: Event


@pytest.mark.parametrize(
    "dtype",
    [pl.Datetime, pl.Datetime("ms"), pl.Datetime("ns", "UTC"), pl.Datetime("us", "Asia/Tokyo")],
)
def test_datetime_column_accepts_any_time_unit_and_time_zone(dtype: pl.DataType):
    df = pl.DataFrame({"at": pl.Series([datetime(2024, 1, 1)], dtype=dtype)})

    assert DataFrame[Stamped](df).height == 1
    assert LazyFrame[Stamped](df.lazy()).collect().height == 1


@pytest.mark.parametrize("dtype", [pl.Duration, pl.Duration("ms")])
def test_datetime_column_rejects_durations(dtype: pl.DataType):
    df = pl.DataFrame({"at": pl.Series([timedelta(0)], dtype=dtype)})

    with pytest.raises(ValidationError, match="^Column 'at': expected datetime, got Duration"):
        DataFrame[Stamped](df)
    with pytest.raises(ValidationError, match="^Column 'at': expected datetime, got Duration"):
        LazyFrame[Stamped](df.lazy())


def test_nested_datetime_field_rejects_durations():
    df = pl.DataFrame({"event": [{"at": timedelta(0)}]})

    with pytest.raises(
        ValidationError, match="^Column 'event.at': expected datetime, got Duration"
    ):
        DataFrame[Nested](df)
