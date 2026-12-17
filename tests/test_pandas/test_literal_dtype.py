"""Tests that a Literal column takes the dtypes a column of its values' type takes (pandas)."""

import re
from typing import Literal, Protocol

import numpy as np
import pandas as pd
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame


class OneOrTwo(Protocol):
    a: Literal[1, 2]


class OnlyOne(Protocol):
    a: Literal[1]


class OnlyTrue(Protocol):
    a: Literal[True]


class XOrY(Protocol):
    a: Literal["x", "y"]


class XOrZero(Protocol):
    a: Literal["x", 0]


class OptionalOneOrTwo(Protocol):
    a: Literal[1, 2] | None


class OptionalXOrZero(Protocol):
    a: Literal["x", 0] | None


@pytest.mark.parametrize(
    ("schema", "values", "message"),
    [
        (OneOrTwo, pd.Series([1.0, 2.0]), "expected int, got float64"),
        # As an int column rejects ints in object
        (OneOrTwo, pd.Series([1, 2], dtype=object), "expected int, got object"),
        (OnlyOne, pd.Series([True]), "expected int, got bool"),
        (OnlyTrue, pd.Series([1]), "expected bool, got int64"),
        (OptionalOneOrTwo, pd.Series([1.0, np.nan]), "expected int, got float64"),
        (XOrZero, pd.Series([0.0]), "expected str | int, got float64"),
        (XOrZero, pd.Series(["x", True], dtype=object), "expected str | int, got object"),
        (
            OptionalXOrZero,
            pd.Series([None, None], dtype="datetime64[ns]"),
            "expected str | int, got datetime64[ns]",
        ),
    ],
)
def test_literal_rejects_a_dtype_its_values_type_rejects(
    schema: type, values: pd.Series, message: str
):
    df = pd.DataFrame({"a": values})

    with pytest.raises(ValidationError, match="^" + re.escape(f"Column 'a': {message}")):
        DataFrame[schema](df)


@pytest.mark.parametrize(
    ("schema", "values"),
    [
        (OneOrTwo, pd.Series([1, 2], dtype="int8")),
        (OneOrTwo, pd.Series([1, 2], dtype="Int64")),
        (OptionalOneOrTwo, pd.Series([1, None], dtype="Int64")),
        (OptionalOneOrTwo, pd.Series([None, None], dtype=object)),
        (OptionalOneOrTwo, pd.Series([np.nan, np.nan])),
        (OnlyTrue, pd.Series([True])),
        (OnlyTrue, pd.Series([True], dtype="boolean")),
        (XOrY, pd.Series(["x", "y"], dtype=object)),
        (XOrY, pd.Series(["x", "y"], dtype="string")),
        (XOrY, pd.Series(["x", "y"], dtype="category")),
        (XOrZero, pd.Series(["x", 0], dtype=object)),
        (XOrZero, pd.Series([0, 0])),
        (OptionalXOrZero, pd.Series([None, None], dtype=object)),
    ],
)
def test_literal_accepts_a_dtype_of_its_values_type(schema: type, values: pd.Series):
    DataFrame[schema](pd.DataFrame({"a": values}))


def test_coerce_converts_a_literal_column_to_its_values_type():
    df = DataFrame[OneOrTwo].coerce(pd.DataFrame({"a": [1.0, 2.0]}))

    assert df["a"].dtype == "int64"
    assert df["a"].tolist() == [1, 2]
