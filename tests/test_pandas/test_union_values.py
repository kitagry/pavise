"""Tests that a union member accepts the values its type accepts on its own (pandas)."""

import re
from typing import Protocol

import numpy as np
import pandas as pd
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame


class IntOrStr(Protocol):
    a: int | str


class IntOrFloat(Protocol):
    a: int | float


class FloatOrStr(Protocol):
    a: float | str


@pytest.mark.parametrize(
    ("schema", "values"),
    [
        (IntOrStr, [1, "x", np.int64(2)]),
        (IntOrFloat, [1, 2.5]),
        (FloatOrStr, [1.5, "x", np.float64(2.5)]),
    ],
)
def test_union_accepts_values_of_its_members(schema: type, values: list[object]):
    df = pd.DataFrame({"a": pd.Series(values, dtype=object)})

    assert len(DataFrame[schema](df)) == len(values)


@pytest.mark.parametrize(
    ("schema", "values", "message"),
    [
        (IntOrStr, pd.Series([True, False]), "expected int | str, got bool"),
        (IntOrStr, pd.Series([1, True], dtype=object), "expected int | str"),
        (IntOrStr, pd.Series([1, np.bool_(True)], dtype=object), "expected int | str"),
        (IntOrFloat, pd.Series([1.5, True], dtype=object), "expected int | float"),
    ],
)
def test_union_rejects_bools_for_int_as_int_does_on_its_own(
    schema: type, values: pd.Series, message: str
):
    with pytest.raises(ValidationError, match="^" + re.escape(f"Column 'a': {message}")):
        DataFrame[schema](pd.DataFrame({"a": values}))


def test_union_rejects_ints_for_float_as_float_does_on_its_own():
    with pytest.raises(
        ValidationError, match="^" + re.escape("Column 'a': expected float | str, got int64")
    ):
        DataFrame[FloatOrStr](pd.DataFrame({"a": [1, 2]}))


class Count(Protocol):
    a: int


def test_int_column_of_bools_lists_the_bools_as_samples():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Count](pd.DataFrame({"a": [True]}))

    assert str(exc_info.value) == (
        "Column 'a': expected int, got bool\n\n"
        "Sample invalid values (showing first 1 of 1):\n  Row 0: True"
    )


def test_union_rejects_numpy_timedelta_for_int():
    """numpy counts timedelta64 as an integer, but it is a duration"""
    df = pd.DataFrame({"a": pd.Series([np.timedelta64(5, "D"), "x"], dtype=object)})

    with pytest.raises(ValidationError, match="^" + re.escape("Column 'a': expected int | str")):
        DataFrame[IntOrStr](df)
