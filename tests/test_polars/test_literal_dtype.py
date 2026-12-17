"""Tests that a Literal column takes the dtypes a column of its values' type takes (polars)."""

import re
from typing import Literal, Protocol

import polars as pl
import pytest

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, LazyFrame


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


@pytest.mark.parametrize(
    ("schema", "values", "message"),
    [
        (OneOrTwo, pl.Series([1.0, 2.0]), "expected int, got Float64"),
        (OneOrTwo, pl.Series([1, 2], dtype=pl.Object), "expected int, got Object"),
        (OnlyOne, pl.Series([True]), "expected int, got Boolean"),
        (OnlyTrue, pl.Series([1]), "expected bool, got Int64"),
        (XOrY, pl.Series(["x"], dtype=pl.Object), "expected str, got Object"),
        (XOrZero, pl.Series([0.0]), "expected str | int, got Float64"),
        (XOrZero, pl.Series(["x", True], dtype=pl.Object), "expected str | int, got Object"),
    ],
)
def test_literal_rejects_a_dtype_its_values_type_rejects(
    schema: type, values: pl.Series, message: str
):
    df = pl.DataFrame({"a": values})

    with pytest.raises(ValidationError, match="^" + re.escape(f"Column 'a': {message}")):
        DataFrame[schema](df)


@pytest.mark.parametrize(
    ("schema", "values"),
    [
        (OneOrTwo, pl.Series([1, 2], dtype=pl.Int8)),
        (OneOrTwo, pl.Series([1, 2], dtype=pl.UInt64)),
        (OnlyTrue, pl.Series([True])),
        (XOrY, pl.Series(["x", "y"])),
        (XOrY, pl.Series(["x", "y"], dtype=pl.Categorical)),
        (XOrY, pl.Series(["x", "y"], dtype=pl.Enum(["x", "y"]))),
        (XOrZero, pl.Series(["x", 0], dtype=pl.Object)),
        (XOrZero, pl.Series([0, 0])),
        (OptionalOneOrTwo, pl.Series([None, None], dtype=pl.Null)),
        (OptionalOneOrTwo, pl.Series([1, None])),
    ],
)
def test_literal_accepts_a_dtype_of_its_values_type(schema: type, values: pl.Series):
    DataFrame[schema](pl.DataFrame({"a": values}))


@pytest.mark.parametrize(
    ("schema", "values"),
    [
        (OneOrTwo, pl.Series([1.0, 2.0])),
        (OneOrTwo, pl.Series([1, 2], dtype=pl.Object)),
        (OneOrTwo, pl.Series([1, 2], dtype=pl.Int8)),
        (OnlyOne, pl.Series([True])),
        (OnlyTrue, pl.Series([1])),
        (XOrY, pl.Series(["x"], dtype=pl.Object)),
        (XOrY, pl.Series(["x"], dtype=pl.Categorical)),
        (XOrZero, pl.Series([0.0])),
        (XOrZero, pl.Series(["x", 0], dtype=pl.Object)),
    ],
)
def test_dataframe_and_lazyframe_give_the_same_answer(schema: type, values: pl.Series):
    df = pl.DataFrame({"a": values})
    try:
        DataFrame[schema](df)
    except ValidationError as error:
        first_line = str(error).partition("\n")[0]
        with pytest.raises(ValidationError, match="^" + re.escape(first_line)):
            LazyFrame[schema](df.lazy()).collect()
    else:
        LazyFrame[schema](df.lazy()).collect()


def test_coerce_converts_a_literal_column_to_its_values_type():
    df = DataFrame[OneOrTwo].coerce(pl.DataFrame({"a": [1.0, 2.0]}))

    assert df.schema["a"] == pl.Int64
    assert df.get_column("a").to_list() == [1, 2]


@pytest.mark.parametrize(
    ("values", "outcome"),
    [
        (pl.Series([None, None], dtype=pl.Object), None),
        (pl.Series([None, None], dtype=pl.Float64), "Column 'a': expected str | int, got Float64"),
    ],
)
def test_literal_of_several_types_judges_a_column_of_only_nulls_by_its_dtype(
    values: pl.Series, outcome: str | None
):
    class Schema(Protocol):
        a: Literal["x", 0] | None

    df = pl.DataFrame({"a": values})
    if outcome is None:
        DataFrame[Schema](df)
    else:
        with pytest.raises(ValidationError, match="^" + re.escape(outcome) + "$"):
            DataFrame[Schema](df)


def test_literal_column_in_another_dtype_shows_only_the_values_of_another_type():
    """As a column of the values' type shows them: the ints in Object are no invalid values"""
    df = pl.DataFrame({"a": pl.Series([1, 2, "z"], dtype=pl.Object)})

    with pytest.raises(ValidationError) as excinfo:
        DataFrame[OneOrTwo](df)

    assert [(case.row, case.value) for case in excinfo.value.failure_cases] == [(2, "z")]


class NestedXOrZero(Protocol):
    a: list[Literal["x", 0]]


@pytest.mark.parametrize("values", [pl.Series([[0, 0]]), pl.Series([["x"]])])
def test_nested_literal_of_several_types_accepts_a_dtype_of_any_of_them(values: pl.Series):
    df = pl.DataFrame({"a": values})

    DataFrame[NestedXOrZero](df)
    LazyFrame[NestedXOrZero](df.lazy()).collect()


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (pl.Series([[0.0]]), "Column 'a[]': expected str | int, got Float64"),
        (pl.Series([[True]]), "Column 'a[]': expected str | int, got Boolean"),
        (pl.Series([[1]]), "Column 'a[]': expected one of ('x', 0), got invalid values"),
        (pl.Series([["y"]]), "Column 'a[]': expected one of ('x', 0), got invalid values"),
    ],
)
def test_nested_literal_of_several_types_rejects_other_dtypes_and_values(
    values: pl.Series, message: str
):
    with pytest.raises(ValidationError, match="^" + re.escape(message)):
        DataFrame[NestedXOrZero](pl.DataFrame({"a": values}))


class NestedZeroOrHalf(Protocol):
    a: list[Literal[0, 1.5]]  # pyright: ignore[reportInvalidTypeForm]


@pytest.mark.parametrize("values", [pl.Series([[0.0, 1.5]]), pl.Series([[0]])])
def test_nested_literal_of_ints_and_floats_accepts_equal_values_of_the_other_type(
    values: pl.Series,
):
    DataFrame[NestedZeroOrHalf](pl.DataFrame({"a": values}))


def test_nested_literal_of_ints_and_floats_rejects_values_of_neither():
    with pytest.raises(ValidationError, match=r"^Column 'a\[\]': expected one of \(0, 1\.5\)"):
        DataFrame[NestedZeroOrHalf](pl.DataFrame({"a": [[1]]}))


def test_nested_literal_of_a_supported_and_an_unsupported_type_names_both():
    class Schema(Protocol):
        a: list[Literal["x", b"y"]]

    with pytest.raises(
        ValidationError, match="^" + re.escape("Column 'a[]': expected str | bytes, got Int64")
    ):
        DataFrame[Schema](pl.DataFrame({"a": [[1]]}))


class Codes(Protocol):
    a: Literal[1, 2]


class Letters(Protocol):
    a: Literal["a", "b"]


class CodeOrNone(Protocol):
    a: Literal[1, 2, None]


@pytest.mark.parametrize(
    ("schema", "message"),
    [(Codes, "expected int, got Null"), (Letters, "expected str, got Null")],
)
@pytest.mark.parametrize("rows", [0, 2])
def test_required_literal_rejects_a_null_column_as_its_values_type_does(
    schema: type, message: str, rows: int
):
    df = pl.DataFrame({"a": pl.Series([None] * rows, dtype=pl.Null)})
    pattern = "^" + re.escape(f"Column 'a': {message}") + "$"

    with pytest.raises(ValidationError, match=pattern):
        DataFrame[schema](df)
    with pytest.raises(ValidationError, match=pattern):
        LazyFrame[schema](df.lazy()).collect()


@pytest.mark.parametrize("schema", [OptionalOneOrTwo, CodeOrNone, XOrZero])
def test_optional_or_mixed_literal_accepts_an_empty_null_column(schema: type):
    df = pl.DataFrame({"a": pl.Series([], dtype=pl.Null)})

    DataFrame[schema](df)
    LazyFrame[schema](df.lazy()).collect()


@pytest.mark.parametrize(("schema", "dtype"), [(Codes, pl.Int64), (Letters, pl.String)])
def test_coerce_gives_an_empty_null_literal_column_its_values_dtype(
    schema: type, dtype: pl.DataType
):
    df = DataFrame[schema].coerce(pl.DataFrame({"a": pl.Series([], dtype=pl.Null)}))

    assert df.schema["a"] == dtype
