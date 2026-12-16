"""Tests that a union member accepts the values its type accepts on its own (polars)."""

import re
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
