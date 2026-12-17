"""Tests for strict="filter", which keeps only the schema's columns, in the schema's order."""

from typing import Any, Protocol

import polars as pl
import pytest

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, LazyFrame
from pavise.types import NotRequiredColumn


class User(Protocol):
    id: int
    name: str
    nick: NotRequiredColumn[str]


RAW = pl.DataFrame({"extra": [0.5], "name": ["a"], "id": [1]})


def test_filter_drops_other_columns_and_orders_by_the_schema():
    df = DataFrame[User](RAW, strict="filter")

    assert isinstance(df, DataFrame)
    assert df.columns == ["id", "name"]
    assert RAW.columns == ["extra", "name", "id"]


def test_filter_keeps_a_not_required_column_that_is_there():
    raw = RAW.with_columns(nick=pl.lit("x"))

    assert DataFrame[User](raw, strict="filter").columns == ["id", "name", "nick"]


def test_filter_still_reports_a_missing_column():
    with pytest.raises(ValidationError, match="Column 'id': missing"):
        DataFrame[User](RAW.drop("id"), strict="filter")


def test_filter_reports_no_dropped_column_with_fail_fast_off():
    with pytest.raises(ValidationError) as error:
        DataFrame[User](RAW.with_columns(id=pl.lit("x")), strict="filter", fail_fast=False)

    assert "unexpected" not in str(error.value)


def test_coerce_filters_before_converting():
    raw = pl.DataFrame({"extra": ["not a number"], "id": [1.0], "name": ["a"]})

    df = DataFrame[User].coerce(raw, strict="filter")

    assert df.columns == ["id", "name"]
    assert df.schema["id"] == pl.Int64


@pytest.mark.parametrize("name", ["^id$", "*", "^.*$"])
def test_filter_takes_names_polars_reads_as_patterns_by_name(name: str):
    # Protocol is a special form to type checkers, but a class at runtime
    bases: tuple[Any, ...] = (Protocol,)
    schema = type("Schema", bases, {"__annotations__": {name: int}})
    raw = pl.DataFrame({"other": ["x"], name: [1], "zz": [2]})

    assert DataFrame[schema](raw, strict="filter").columns == [name]
    assert LazyFrame[schema](raw.lazy(), strict="filter").collect().columns == [name]


def test_lazyframe_filter_adds_the_selection_to_the_query():
    collected = 0

    def count(df: pl.DataFrame) -> pl.DataFrame:
        nonlocal collected
        collected += 1
        return df

    lf = RAW.lazy().map_batches(count, schema=RAW.schema, validate_output_schema=False)
    filtered = LazyFrame[User](lf, strict="filter")

    assert collected == 0
    assert isinstance(filtered, LazyFrame)
    assert filtered.collect_schema().names() == ["id", "name"]
    assert filtered.collect().columns == ["id", "name"]


def test_lazyframe_filter_still_reports_a_missing_column():
    with pytest.raises(ValidationError, match="Column 'id': missing"):
        LazyFrame[User](RAW.drop("id").lazy(), strict="filter")


def test_strict_rejects_an_unknown_string():
    with pytest.raises(ValueError, match="strict"):
        DataFrame[User](RAW, strict="filtr")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="strict"):
        LazyFrame[User](RAW.lazy(), strict="filtr")  # pyright: ignore[reportArgumentType]


def test_filter_picks_a_temporary_name_no_column_has():
    bases: tuple[Any, ...] = (Protocol,)
    schema = type("Schema", bases, {"__annotations__": {"^a$": int, "__pavise_0": str}})
    raw = pl.DataFrame({"__pavise_0": ["x"], "^a$": [1], "extra": [0]})

    df = LazyFrame[schema](raw.lazy(), strict="filter").collect()

    assert df.to_dicts() == [{"^a$": 1, "__pavise_0": "x"}]


def test_filter_keeps_a_column_named_index():
    """polars has no index, so the schema's __index__ is a column"""

    class Indexed(Protocol):
        __index__: int
        id: int

    raw = pl.DataFrame({"extra": [0], "id": [1], "__index__": [2]})

    assert DataFrame[Indexed](raw, strict="filter").columns == ["__index__", "id"]
    assert LazyFrame[Indexed](raw.lazy(), strict="filter").collect().columns == ["__index__", "id"]
