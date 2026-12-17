"""Tests that a union member accepts the values its type accepts on its own (polars)."""

import re
from datetime import date, datetime
from typing import Protocol

import polars as pl
import pytest

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame


class IntOrStr(Protocol):
    a: int | str


class IntOrFloat(Protocol):
    a: int | float


class FloatOrStr(Protocol):
    a: float | str


@pytest.mark.parametrize(
    ("schema", "values"),
    [
        (IntOrStr, pl.Series([1, "x"], dtype=pl.Object)),
        (IntOrFloat, pl.Series([1, 2.5], dtype=pl.Object)),
        (FloatOrStr, pl.Series([1.5, "x"], dtype=pl.Object)),
        (FloatOrStr, pl.Series([1.5, 2.5])),
    ],
)
def test_union_accepts_values_of_its_members(schema: type, values: pl.Series):
    assert DataFrame[schema](pl.DataFrame({"a": values})).height == 2


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (pl.Series([1, 2]), "expected float | str, got Int64"),
        (pl.Series([1.5, 1], dtype=pl.Object), "expected float | str, got Object"),
    ],
)
def test_union_rejects_ints_for_float_as_float_does_on_its_own(values: pl.Series, message: str):
    with pytest.raises(ValidationError, match="^" + re.escape(f"Column 'a': {message}")):
        DataFrame[FloatOrStr](pl.DataFrame({"a": values}))


def test_union_rejects_bools_for_int_as_int_does_on_its_own():
    with pytest.raises(
        ValidationError, match="^" + re.escape("Column 'a': expected int | str, got Boolean")
    ):
        DataFrame[IntOrStr](pl.DataFrame({"a": [True]}))


class Ratio(Protocol):
    a: float


def test_float_column_of_ints_lists_the_ints_as_samples():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Ratio](pl.DataFrame({"a": [1]}))

    assert str(exc_info.value) == (
        "Column 'a': expected float, got Int64\n\n"
        "Sample invalid values (showing first 1 of 1):\n  Row 0: 1"
    )


class DateOrStr(Protocol):
    a: date | str


class DateOrDatetime(Protocol):
    a: date | datetime


@pytest.mark.parametrize(
    "values",
    [
        pl.Series([datetime(2026, 1, 1, 12)]),
        pl.Series([datetime(2026, 1, 1)]),
        pl.Series([date(2026, 1, 1), datetime(2026, 1, 1, 12)], dtype=pl.Object),
    ],
)
def test_union_rejects_datetimes_for_date_as_date_does_on_its_own(values: pl.Series):
    with pytest.raises(ValidationError, match="^" + re.escape("Column 'a': expected date | str")):
        DataFrame[DateOrStr](pl.DataFrame({"a": values}))


@pytest.mark.parametrize(
    ("schema", "values"),
    [
        (DateOrStr, pl.Series([date(2026, 1, 1)])),
        (DateOrStr, pl.Series([date(2026, 1, 1), "x"], dtype=pl.Object)),
        (DateOrDatetime, pl.Series([date(2026, 1, 1), datetime(2026, 1, 1, 12)], dtype=pl.Object)),
    ],
)
def test_union_accepts_dates_for_date_and_datetimes_for_datetime(schema: type, values: pl.Series):
    assert DataFrame[schema](pl.DataFrame({"a": values})).height == len(values)


class Day(Protocol):
    a: date


def test_date_column_of_datetimes_lists_the_datetimes_as_samples():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Day](pl.DataFrame({"a": [datetime(2026, 1, 1, 12)]}))

    assert str(exc_info.value) == (
        "Column 'a': expected date, got Datetime(time_unit='us', time_zone=None)\n\n"
        "Sample invalid values (showing first 1 of 1):\n"
        "  Row 0: datetime.datetime(2026, 1, 1, 12, 0)"
    )
