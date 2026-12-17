"""Tests that a Literal column takes the dtypes a column of its values' type takes (pandas)."""

import re
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd
import pyarrow as pa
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


class NestedXOrZero(Protocol):
    a: list[Literal["x", 0]]


def _list_column(values: list[Any], element: Any) -> pd.Series:
    return pd.Series(values, dtype=pd.ArrowDtype(pa.list_(element)))


@pytest.mark.parametrize(
    "values",
    [_list_column([[0, 0]], pa.int64()), _list_column([["x"]], pa.string())],
)
def test_nested_literal_of_several_types_accepts_a_dtype_of_any_of_them(values: pd.Series):
    DataFrame[NestedXOrZero](pd.DataFrame({"a": values}))


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (
            _list_column([[0.0]], pa.float64()),
            "Column 'a[]': expected str | int, got double",
        ),
        (_list_column([[True]], pa.bool_()), "Column 'a[]': expected str | int, got bool"),
        (
            _list_column([[1]], pa.int64()),
            "Column 'a[]': expected one of ('x', 0), got invalid values",
        ),
        (
            _list_column([["y"]], pa.string()),
            "Column 'a[]': expected one of ('x', 0), got invalid values",
        ),
    ],
)
def test_nested_literal_of_several_types_rejects_other_dtypes_and_values(
    values: pd.Series, message: str
):
    with pytest.raises(ValidationError, match="^" + re.escape(message)):
        DataFrame[NestedXOrZero](pd.DataFrame({"a": values}))


class NestedZeroOrHalf(Protocol):
    a: list[Literal[0, 1.5]]  # pyright: ignore[reportInvalidTypeForm]


@pytest.mark.parametrize(
    "values",
    [_list_column([[0.0, 1.5]], pa.float64()), _list_column([[0]], pa.int64())],
)
def test_nested_literal_of_ints_and_floats_accepts_equal_values_of_the_other_type(
    values: pd.Series,
):
    DataFrame[NestedZeroOrHalf](pd.DataFrame({"a": values}))


def test_nested_literal_of_ints_and_floats_rejects_values_of_neither():
    with pytest.raises(ValidationError, match=r"^Column 'a\[\]': expected one of \(0, 1\.5\)"):
        DataFrame[NestedZeroOrHalf](pd.DataFrame({"a": _list_column([[1]], pa.int64())}))


def test_nested_literal_of_a_supported_and_an_unsupported_type_names_both():
    class Schema(Protocol):
        a: list[Literal["x", b"y"]]

    with pytest.raises(
        ValidationError, match="^" + re.escape("Column 'a[]': expected str | bytes, got ")
    ):
        DataFrame[Schema](pd.DataFrame({"a": _list_column([[1]], pa.int64())}))


class Codes(Protocol):
    a: Literal[1, 2]


class Letters(Protocol):
    a: Literal["a", "b"]


class CodeOrNone(Protocol):
    a: Literal[1, 2, None]


@pytest.mark.parametrize(
    ("schema", "dtype", "message"),
    [
        (Codes, object, "expected int, got object"),
        (Codes, float, "expected int, got float64"),
        (Letters, float, "expected str, got float64"),
    ],
)
def test_required_literal_rejects_an_empty_untyped_column_as_its_values_type_does(
    schema: type, dtype: Any, message: str
):
    df = pd.DataFrame({"a": pd.Series([], dtype=dtype)})

    with pytest.raises(ValidationError, match="^" + re.escape(f"Column 'a': {message}") + "$"):
        DataFrame[schema](df)


@pytest.mark.parametrize(
    ("schema", "dtype"),
    [
        (Letters, object),  # object is the dtype of str
        (OptionalOneOrTwo, object),
        (OptionalOneOrTwo, float),
        (CodeOrNone, object),
        (CodeOrNone, float),
        (XOrZero, object),
    ],
)
def test_literal_accepts_an_empty_column_its_values_type_or_optional_accepts(
    schema: type, dtype: Any
):
    DataFrame[schema](pd.DataFrame({"a": pd.Series([], dtype=dtype)}))


@pytest.mark.parametrize("dtype", [object, float])
def test_coerce_gives_an_empty_untyped_literal_column_its_values_dtype(dtype: Any):
    df = DataFrame[Codes].coerce(pd.DataFrame({"a": pd.Series([], dtype=dtype)}))

    assert df["a"].dtype == "int64"
