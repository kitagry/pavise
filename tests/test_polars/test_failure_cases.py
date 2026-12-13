"""Tests for ValidationError.failure_cases on the polars backend."""

from typing import Annotated, Literal, Protocol

import polars as pl
import pytest

from pavise.checks import Key, UniqueKeys, dataframe_check
from pavise.exceptions import FailureCase, ValidationError, ValidationErrorGroup
from pavise.polars import DataFrame, LazyFrame
from pavise.validators import Custom, Ge, Regex, Unique


def _failure_cases(schema: type, df: pl.DataFrame, **kwargs: bool) -> list[FailureCase]:
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[schema](df, **kwargs)
    return exc_info.value.failure_cases


class Age(Protocol):
    age: Annotated[int, Ge(0)]


def test_validator_failure_cases_hold_every_invalid_row_number():
    df = pl.DataFrame({"age": [-1, 5, -2, -3, -4, -5, -6]})

    cases = _failure_cases(Age, df)

    assert cases == [
        FailureCase("age", None, "Ge(value=0)", row, value)
        for row, value in [(0, -1), (2, -2), (3, -3), (4, -4), (5, -5), (6, -6)]
    ]


def test_validator_failure_cases_outside_the_batch():
    """Validators that cannot be batched run on their own and report the same cases"""
    cases = _failure_cases(Age, pl.DataFrame({"age": pl.Series([1, -1], dtype=pl.Int8)}))

    assert cases == [FailureCase("age", None, "Ge(value=0)", 1, -1)]


class Named(Protocol):
    name: Annotated[str, Custom(lambda s: s.istitle(), "must be title case"), Regex("[A-Z].*")]


def test_custom_failure_cases_name_the_check_by_its_message():
    cases = _failure_cases(Named, pl.DataFrame({"name": ["Ann", "bob"]}))

    assert cases == [FailureCase("name", None, "Custom('must be title case')", 1, "bob")]


class Name(Protocol):
    name: str


def test_nullable_failure_cases_hold_the_null_rows():
    cases = _failure_cases(Name, pl.DataFrame({"name": ["a", None, None]}))

    assert cases == [
        FailureCase("name", None, "nullable", 1),
        FailureCase("name", None, "nullable", 2),
    ]


class Count(Protocol):
    count: int


def test_dtype_failure_cases_hold_the_values_of_another_type():
    df = pl.DataFrame({"count": pl.Series([1, "x"], dtype=pl.Object)})

    cases = _failure_cases(Count, df)

    assert cases == [FailureCase("count", None, "dtype", 1, "x")]


def test_dtype_failure_case_of_a_whole_column():
    cases = _failure_cases(Count, pl.DataFrame({"count": ["x", "y"]}))

    assert cases == [
        FailureCase("count", None, "dtype", 0, "x"),
        FailureCase("count", None, "dtype", 1, "y"),
    ]


def test_missing_column_failure_case():
    cases = _failure_cases(Count, pl.DataFrame({"other": [1]}))

    assert cases == [FailureCase("count", None, "missing")]


class Status(Protocol):
    status: Literal["ok", "ng"]


def test_literal_failure_cases_hold_the_values_not_allowed():
    cases = _failure_cases(Status, pl.DataFrame({"status": ["ok", "bad"]}))

    assert cases == [FailureCase("status", None, "literal", 1, "bad")]


def test_strict_failure_cases_hold_each_extra_column():
    df = pl.DataFrame({"count": [1], "b": [1], "a": [1]})

    cases = _failure_cases(Count, df, strict=True)

    assert cases == [
        FailureCase(None, None, "strict", value="a"),
        FailureCase(None, None, "strict", value="b"),
    ]


def test_lazyframe_failure_cases_of_the_schema():
    with pytest.raises(ValidationError) as exc_info:
        LazyFrame[Count](pl.LazyFrame({"count": ["x"]}))

    assert exc_info.value.failure_cases == [FailureCase("count", None, "dtype")]


class User(UniqueKeys[Key[Literal["user_id", "date"]]], Protocol):
    user_id: int
    date: str


def test_unique_key_failure_cases_hold_every_duplicated_row_with_its_key():
    df = pl.DataFrame({"user_id": [1, 1, 2, 1], "date": ["d", "d", "d", "d"]})

    cases = _failure_cases(User, df)

    check = "unique_key('user_id', 'date')"
    key = {"user_id": 1, "date": "d"}
    assert cases == [FailureCase(None, None, check, row, key) for row in [0, 1, 3]]


class UniqueId(Protocol):
    id: Annotated[int, Unique()]


def test_unique_validator_failure_cases_hold_every_duplicated_row():
    cases = _failure_cases(UniqueId, pl.DataFrame({"id": [1, 2, 1]}))

    assert cases == [
        FailureCase("id", None, "Unique()", 0, 1),
        FailureCase("id", None, "Unique()", 2, 1),
    ]


@dataframe_check(lambda df: df["start"] < df["end"], name="start_before_end")
class Event(Protocol):
    start: int
    end: int


def test_dataframe_check_failure_cases_hold_every_failing_row():
    df = pl.DataFrame({"start": [1, 5, 9], "end": [2, 3, 1], "note": ["x", "y", "z"]})

    cases = _failure_cases(Event, df)

    check = "dataframe_check('start_before_end')"
    assert cases == [
        FailureCase(None, None, check, 1, {"start": 5, "end": 3}),
        FailureCase(None, None, check, 2, {"start": 9, "end": 1}),
    ]


@dataframe_check(lambda df: df.height > 1, name="has_rows")
class Rows(Protocol):
    a: int


def test_boolean_dataframe_check_failure_case_is_for_the_dataframe():
    cases = _failure_cases(Rows, pl.DataFrame({"a": [1]}))

    assert cases == [FailureCase(None, None, "dataframe_check('has_rows')")]


class Both(Protocol):
    name: str
    age: Annotated[int, Ge(0)]


def test_fail_fast_false_failure_cases_join_every_error():
    df = pl.DataFrame({"name": [None, "a"], "age": [1, -1]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Both](df, fail_fast=False)

    assert exc_info.value.failure_cases == [
        FailureCase("name", None, "nullable", 0),
        FailureCase("age", None, "Ge(value=0)", 1, -1),
    ]


class Ints(Protocol):
    a: int


def test_coerce_failure_cases_hold_the_values_that_would_change():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Ints].coerce(pl.DataFrame({"a": [1.0, 1.5, 2.25]}))

    assert exc_info.value.failure_cases == [
        FailureCase("a", None, "coerce", 1, 1.5),
        FailureCase("a", None, "coerce", 2, 2.25),
    ]


class Tags(Protocol):
    tags: list[Annotated[str, Regex("[a-z]+")]]


def test_nested_failure_cases_hold_the_path_and_the_invalid_element():
    cases = _failure_cases(Tags, pl.DataFrame({"tags": [["a", "B"], ["c"], ["D"]]}))

    assert cases == [
        FailureCase("tags", "tags[]", "Regex(pattern='[a-z]+')", 0, "B"),
        FailureCase("tags", "tags[]", "Regex(pattern='[a-z]+')", 2, "D"),
    ]


def test_nested_null_failure_cases_hold_the_rows():
    cases = _failure_cases(Tags, pl.DataFrame({"tags": [["a", None], ["c"]]}))

    assert cases == [FailureCase("tags", "tags[]", "nullable", 0)]


class Levels(Protocol):
    levels: list[Literal["low", "high"]]


def test_nested_literal_failure_cases_hold_the_values_not_allowed():
    cases = _failure_cases(Levels, pl.DataFrame({"levels": [["low"], ["mid", "high", "top"]]}))

    assert cases == [
        FailureCase("levels", "levels[]", "literal", 1, "mid"),
        FailureCase("levels", "levels[]", "literal", 1, "top"),
    ]


class IntOrStr(Protocol):
    a: int | str


def test_nulls_in_a_non_optional_union_column_are_a_nullable_error():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[IntOrStr](pl.DataFrame({"a": pl.Series([1, None, "x", 2.5], dtype=pl.Object)}))

    assert str(exc_info.value) == "Column 'a': is non-optional but contains null values"
    assert exc_info.value.failure_cases == [FailureCase("a", None, "nullable", 1)]


class OptionalIntOrStr(Protocol):
    a: int | str | None


def test_nulls_in_an_optional_union_column_pass_and_other_types_fail():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[OptionalIntOrStr](
            pl.DataFrame({"a": pl.Series([1, None, "x", 2.5], dtype=pl.Object)})
        )

    assert exc_info.value.failure_cases == [FailureCase("a", None, "dtype", 3, 2.5)]


class DunderIndexColumn(Protocol):
    __index__: int


def test_a_column_called_index_is_named_as_a_column_on_polars():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[DunderIndexColumn](pl.DataFrame({"a": [1]}))

    assert str(exc_info.value) == "Column '__index__': missing"
