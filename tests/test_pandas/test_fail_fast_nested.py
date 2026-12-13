"""Tests for fail_fast=False inside List and Struct columns on the pandas backend."""

from typing import Annotated, Any, Protocol, TypedDict, cast

import pandas as pd
import pytest

from pavise.exceptions import ValidationError, ValidationErrorGroup
from pavise.pandas import DataFrame
from pavise.validators import Custom, Ge, MaxLen, MinLen, Regex

pa = pytest.importorskip("pyarrow")


def _messages(error: ValidationErrorGroup) -> list[str]:
    return [str(e).splitlines()[0] for e in error.exceptions]


class Address(TypedDict):
    zip: Annotated[str, MaxLen(3)]
    city: str


class Customer(Protocol):
    address: Address
    tags: list[Annotated[str, MinLen(2), Regex("[a-z]+")]]
    score: Annotated[int, Ge(0)]


ADDRESS = pa.struct([("zip", pa.string()), ("city", pa.string())])


def _customers(addresses: list[dict[str, Any]], address_type: Any = ADDRESS) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "address": pd.Series(addresses, dtype=pd.ArrowDtype(address_type)),
            "tags": pd.Series(
                [["a", "B"]] * len(addresses), dtype=pd.ArrowDtype(pa.list_(pa.string()))
            ),
            "score": [-1] * len(addresses),
        }
    )


def test_fail_fast_false_reports_every_error_inside_nested_columns():
    df = _customers([{"zip": "1234", "city": None}])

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
    address_type = pa.struct([("zip", pa.int64()), ("city", pa.int64())])
    df = _customers([{"zip": 1234, "city": None}], address_type)

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Customer](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'address.zip': expected str, got int64",
        "Column 'address.city': expected str, got int64",
        "Column 'tags[]': contains strings shorter than minimum length",
        "Column 'tags[]': contains values that don't match the pattern",
        "Column 'score': values must be >= 0",
    ]


def test_nested_columns_fail_fast_by_default():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Customer](_customers([{"zip": "1234", "city": None}]))

    assert type(exc_info.value) is ValidationError


class ZipOnly(TypedDict):
    zip: str


class Checked(Protocol):
    address: Annotated[ZipOnly, Custom(lambda a: a["zip"].startswith("1"), "zip must start with 1")]
    tags: Annotated[list[str], Custom(lambda t: all(x.islower() for x in t), "tags must be lower")]


def test_fail_fast_false_skips_validators_above_a_failed_path():
    df = pd.DataFrame(
        {
            "address": pd.Series(
                [{"zip": 123}], dtype=pd.ArrowDtype(pa.struct([("zip", pa.int64())]))
            ),
            "tags": pd.Series([["a", None]], dtype=pd.ArrowDtype(pa.list_(pa.string()))),
        }
    )

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Checked](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'address.zip': expected str, got int64",
        "Column 'tags[]': is non-optional but contains null values",
    ]


class Inner(TypedDict):
    b: str


def test_fail_fast_false_tells_a_column_path_from_a_field_path_of_the_same_name():
    # "a.b" cannot be written as a class attribute
    schema = type(
        "Schema", (cast(Any, Protocol),), {"__annotations__": {"a.b": list[str], "a": Inner}}
    )
    df = pd.DataFrame(
        {
            "a.b": pd.Series([1], dtype=pd.ArrowDtype(pa.int64())),
            "a": pd.Series([{"b": None}], dtype=pd.ArrowDtype(pa.struct([("b", pa.string())]))),
        }
    )

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[schema](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'a.b': expected list[str], got int64[pyarrow]",
        "Column 'a.b': is non-optional but contains null values",
    ]
