"""Tests for make_empty with dtypes written as classes (polars)."""

from collections.abc import Callable
from typing import Protocol, cast

import polars as pl
import pytest

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, LazyFrame


def _schema(annotation: object) -> type:
    # Built dynamically because string annotations cannot see a parametrized local type
    return type("Schema", (cast(type, Protocol),), {"__annotations__": {"a": annotation}})


@pytest.mark.parametrize("dtype_class", [pl.Enum, pl.List, pl.Struct, pl.Array])
@pytest.mark.parametrize(
    "make_empty",
    [
        pytest.param(lambda schema: DataFrame[schema].make_empty(), id="DataFrame"),
        pytest.param(lambda schema: LazyFrame[schema].make_empty(), id="LazyFrame"),
    ],
)
def test_make_empty_names_a_column_whose_dtype_class_needs_arguments(
    make_empty: Callable[[type], object], dtype_class: type
):
    with pytest.raises(ValidationError) as exc_info:
        make_empty(_schema(dtype_class))

    assert str(exc_info.value) == (
        f"Column 'a': make_empty cannot create a {dtype_class.__name__} without its "
        f"arguments; declare the column with an instance, such as "
        f"{dtype_class.__name__}(...)"
    )


@pytest.mark.parametrize("dtype_class", [pl.Datetime, pl.Categorical, pl.Int8])
def test_make_empty_creates_a_dtype_class_that_needs_no_arguments(dtype_class: type):
    empty = DataFrame[_schema(dtype_class)].make_empty()

    assert empty.schema["a"] == dtype_class


@pytest.mark.parametrize(
    ("annotation", "where"),
    [
        pytest.param(list[pl.Enum], "a[]", id="list"),
        pytest.param(list[list[pl.List]], "a[][]", id="nested list"),
    ],
)
def test_make_empty_names_where_in_a_nested_column_the_dtype_class_is(
    annotation: object, where: str
):
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[_schema(annotation)].make_empty()

    assert str(exc_info.value).startswith(f"Column '{where}': make_empty cannot create a ")
    assert exc_info.value.column_name == "a"


def test_coerce_leaves_an_all_null_nested_column_of_a_dtype_class_to_validation():
    """No dtype can be chosen for the column, so validation reports it"""
    schema = _schema(list[pl.Enum] | None)
    df = pl.DataFrame({"a": pl.Series([None], dtype=pl.Float64)})

    with pytest.raises(ValidationError, match="^Column 'a': expected list"):
        DataFrame[schema].coerce(df)
