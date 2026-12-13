"""Tests for fail_fast=False inside List and Struct columns on the polars backend."""

from typing import Annotated, Any, Protocol, TypedDict, cast

import polars as pl
import pytest

from pavise.exceptions import ValidationError, ValidationErrorGroup
from pavise.polars import DataFrame, LazyFrame
from pavise.validators import Custom, Ge, MaxLen, MinLen, Regex


def _messages(error: ValidationErrorGroup) -> list[str]:
    return [str(e).splitlines()[0] for e in error.exceptions]


class Address(TypedDict):
    zip: Annotated[str, MaxLen(3)]
    city: str


class Customer(Protocol):
    address: Address
    tags: list[Annotated[str, MinLen(2), Regex("[a-z]+")]]
    score: Annotated[int, Ge(0)]


def _customers(address: dict[str, Any], address_type: Any = None) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "address": pl.Series([address], dtype=address_type),
            "tags": [["a", "B"]],
            "score": [-1],
        }
    )


def test_fail_fast_false_reports_every_error_inside_nested_columns():
    df = _customers({"zip": "1234", "city": None}, pl.Struct({"zip": pl.String, "city": pl.String}))

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Customer](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'address.zip': contains strings longer than maximum length",
        "Column 'address.city': is non-optional but contains null values",
        "Column 'tags[]': contains strings shorter than minimum length",
        "Column 'tags[]': contains values that don't match the pattern",
        "Column 'score': values must be >= 0",
    ]


def test_fail_fast_false_reports_every_nested_type_error_and_skips_their_values():
    df = _customers({"zip": 1234, "city": 1})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Customer](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'address.zip': expected str, got Int64",
        "Column 'address.city': expected str, got Int64",
        "Column 'tags[]': contains strings shorter than minimum length",
        "Column 'tags[]': contains values that don't match the pattern",
        "Column 'score': values must be >= 0",
    ]


def test_lazyframe_fail_fast_false_reports_every_nested_type_error():
    lf = _customers({"zip": 1234, "city": 1}).lazy()

    with pytest.raises(ValidationErrorGroup) as exc_info:
        LazyFrame[Customer](lf, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'address.zip': expected str, got Int64",
        "Column 'address.city': expected str, got Int64",
    ]


def test_nested_columns_fail_fast_by_default():
    df = _customers({"zip": "1234", "city": None}, pl.Struct({"zip": pl.String, "city": pl.String}))

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Customer](df)

    assert type(exc_info.value) is ValidationError


class ZipOnly(TypedDict):
    zip: str


class Checked(Protocol):
    address: Annotated[ZipOnly, Custom(lambda a: a["zip"].startswith("1"), "zip must start with 1")]
    tags: Annotated[list[str], Custom(lambda t: all(x.islower() for x in t), "tags must be lower")]


def test_fail_fast_false_skips_validators_above_a_failed_path():
    df = pl.DataFrame({"address": [{"zip": 123}], "tags": [["a", None]]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Checked](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'address.zip': expected str, got Int64",
        "Column 'tags[]': is non-optional but contains null values",
    ]


class Inner(TypedDict):
    b: str
    c: str


def test_fail_fast_false_tells_a_column_path_from_a_field_path_of_the_same_name():
    # "a.b" cannot be written as a class attribute
    schema = type(
        "Schema", (cast(Any, Protocol),), {"__annotations__": {"a.b": list[str], "a": Inner}}
    )
    # c keeps the struct from being null: polars 1.0 reads a struct of only nulls as null
    df = pl.DataFrame({"a.b": [1], "a": [{"b": None, "c": "x"}]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[schema](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'a.b': expected list[str], got Int64",
        "Column 'a.b': is non-optional but contains null values",
    ]
