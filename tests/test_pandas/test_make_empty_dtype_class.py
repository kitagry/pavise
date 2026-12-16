"""Tests for make_empty with dtypes written as classes (pandas)."""

from typing import Annotated, Protocol, cast

import pandas as pd
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame


def _schema(annotation: object) -> type:
    # Built dynamically because string annotations cannot see a parametrized local type
    return type("Schema", (cast(type, Protocol),), {"__annotations__": {"a": annotation}})


@pytest.mark.parametrize("dtype_class", [pd.DatetimeTZDtype, pd.ArrowDtype, pd.PeriodDtype])
def test_make_empty_names_a_column_whose_dtype_class_needs_arguments(dtype_class: type):
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[_schema(dtype_class)].make_empty()

    assert str(exc_info.value) == (
        f"Column 'a': make_empty cannot create a {dtype_class.__name__} without its "
        f"arguments; declare the column with an instance, such as "
        f"{dtype_class.__name__}(...)"
    )
    assert exc_info.value.column_name == "a"


@pytest.mark.parametrize("dtype_class", [pd.Int64Dtype, pd.CategoricalDtype, pd.StringDtype])
def test_make_empty_creates_a_dtype_class_that_needs_no_arguments(dtype_class: type):
    empty = DataFrame[_schema(dtype_class)].make_empty()

    assert isinstance(empty["a"].dtype, dtype_class)


def test_make_empty_names_an_index_whose_dtype_class_needs_arguments():
    with pytest.raises(ValidationError, match="^Index: make_empty cannot create a PeriodDtype"):
        DataFrame[_schema_with_index(pd.PeriodDtype)].make_empty()


@pytest.mark.parametrize(
    ("index", "label"),
    [
        pytest.param(tuple[int, pd.PeriodDtype], "Index level 1", id="unnamed"),
        pytest.param(
            Annotated[tuple[int, pd.PeriodDtype], ("x", "y")], "Index level 1 ('y')", id="named"
        ),
    ],
)
def test_make_empty_names_a_multiindex_level_whose_dtype_class_needs_arguments(
    index: object, label: str
):
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[_schema_with_index(index)].make_empty()

    assert str(exc_info.value).startswith(f"{label}: make_empty cannot create a PeriodDtype")


def _schema_with_index(annotation: object) -> type:
    return type(
        "Schema", (cast(type, Protocol),), {"__annotations__": {"__index__": annotation, "a": int}}
    )
