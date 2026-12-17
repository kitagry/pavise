"""Tests for strict="filter", which keeps only the schema's columns, in the schema's order."""

from typing import Annotated, Protocol

import pandas as pd
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame
from pavise.types import NotRequiredColumn


class User(Protocol):
    __index__: Annotated[int, "uid"]
    id: int
    name: str
    nick: NotRequiredColumn[str]


def _raw() -> pd.DataFrame:
    return pd.DataFrame(
        {"extra": [0.5], "name": ["a"], "id": [1]}, index=pd.Index([10], name="uid")
    )


def test_filter_drops_other_columns_and_orders_by_the_schema():
    df = DataFrame[User](_raw(), strict="filter")

    assert isinstance(df, DataFrame)
    assert list(df.columns) == ["id", "name"]
    assert df.index.tolist() == [10]
    assert df.index.name == "uid"


def test_filter_keeps_a_not_required_column_that_is_there():
    raw = _raw().assign(nick=["x"])

    assert list(DataFrame[User](raw, strict="filter").columns) == ["id", "name", "nick"]


def test_filter_leaves_the_given_dataframe_as_it_is():
    raw = _raw()
    DataFrame[User](raw, strict="filter")

    assert list(raw.columns) == ["extra", "name", "id"]


def test_filter_still_reports_a_missing_column():
    with pytest.raises(ValidationError, match="Column 'id': missing"):
        DataFrame[User](_raw().drop(columns="id"), strict="filter")


def test_filter_reports_no_dropped_column_with_fail_fast_off():
    with pytest.raises(ValidationError) as error:
        DataFrame[User](_raw().assign(id=["x"]), strict="filter", fail_fast=False)

    assert "unexpected" not in str(error.value)


def test_coerce_filters_before_converting():
    raw = pd.DataFrame({"extra": ["not a number"], "id": [1.0], "name": ["a"]})

    df = DataFrame[User].coerce(raw.set_index(pd.Index([1], name="uid")), strict="filter")

    assert list(df.columns) == ["id", "name"]
    assert df["id"].dtype == "int64"


def test_strict_rejects_an_unknown_string():
    with pytest.raises(ValueError, match="strict"):
        DataFrame[User](_raw(), strict="filtr")  # pyright: ignore[reportArgumentType]
