"""Tests for ValidationError.failure_cases on the pandas backend."""

from typing import Annotated, Literal, Protocol

import pandas as pd
import pytest

from pavise.checks import Key, UniqueKeys, dataframe_check
from pavise.exceptions import FailureCase, ValidationError, ValidationErrorGroup
from pavise.pandas import DataFrame
from pavise.validators import Custom, Ge, Regex, Unique


def _failure_cases(schema: type, df: pd.DataFrame, **kwargs: bool) -> list[FailureCase]:
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[schema](df, **kwargs)
    return exc_info.value.failure_cases


class Age(Protocol):
    age: Annotated[int, Ge(0)]


def test_validator_failure_cases_hold_every_invalid_row_with_its_label():
    df = pd.DataFrame({"age": [-1, 5, -2, -3, -4, -5, -6]}, index=list("abcdefg"))

    cases = _failure_cases(Age, df)

    assert cases == [
        FailureCase("age", None, "Ge(value=0)", row, value)
        for row, value in [("a", -1), ("c", -2), ("d", -3), ("e", -4), ("f", -5), ("g", -6)]
    ]
    assert type(cases[0].value) is int


class Named(Protocol):
    name: Annotated[str, Custom(lambda s: s.istitle(), "must be title case"), Regex("[A-Z].*")]


def test_custom_failure_cases_name_the_check_by_its_message():
    cases = _failure_cases(Named, pd.DataFrame({"name": ["Ann", "bob"]}))

    assert cases == [FailureCase("name", None, "Custom('must be title case')", 1, "bob")]


class Name(Protocol):
    name: str


def test_nullable_failure_cases_hold_the_null_rows():
    cases = _failure_cases(Name, pd.DataFrame({"name": ["a", None, None]}))

    assert cases == [
        FailureCase("name", None, "nullable", 1),
        FailureCase("name", None, "nullable", 2),
    ]


class Count(Protocol):
    count: int


def test_dtype_failure_cases_hold_the_values_of_another_type():
    cases = _failure_cases(Count, pd.DataFrame({"count": [1, "x", 2.5]}))

    assert cases == [
        FailureCase("count", None, "dtype", 1, "x"),
        FailureCase("count", None, "dtype", 2, 2.5),
    ]


def test_dtype_failure_case_without_invalid_values_is_for_the_column():
    cases = _failure_cases(Count, pd.DataFrame({"count": pd.Series([1], dtype=object)}))

    assert cases == [FailureCase("count", None, "dtype")]


def test_missing_column_failure_case():
    assert _failure_cases(Count, pd.DataFrame({"other": [1]})) == [
        FailureCase("count", None, "missing")
    ]


def test_duplicate_column_failure_case():
    df = pd.DataFrame([[1, 2]], columns=["count", "count"])

    assert _failure_cases(Count, df) == [FailureCase("count", None, "duplicate_column")]


class Status(Protocol):
    status: Literal["ok", "ng"]


def test_literal_failure_cases_hold_the_values_not_allowed():
    cases = _failure_cases(Status, pd.DataFrame({"status": ["ok", "bad"]}))

    assert cases == [FailureCase("status", None, "literal", 1, "bad")]


def test_strict_failure_cases_hold_each_extra_column():
    cases = _failure_cases(Count, pd.DataFrame({"count": [1], "b": [1], "a": [1]}), strict=True)

    assert cases == [
        FailureCase(None, None, "strict", value="a"),
        FailureCase(None, None, "strict", value="b"),
    ]


class User(UniqueKeys[Key[Literal["user_id", "date"]]], Protocol):
    user_id: int
    date: str


def test_unique_key_failure_cases_hold_every_duplicated_row_with_its_key():
    df = pd.DataFrame(
        {"user_id": [1, 1, 2, 1], "date": ["d", "d", "d", "d"]}, index=[10, 11, 12, 13]
    )

    cases = _failure_cases(User, df)

    check = "unique_key('user_id', 'date')"
    key = {"user_id": 1, "date": "d"}
    assert cases == [FailureCase(None, None, check, row, key) for row in [10, 11, 13]]


class UniqueId(Protocol):
    id: Annotated[int, Unique()]


def test_unique_validator_failure_cases_hold_every_duplicated_row():
    cases = _failure_cases(UniqueId, pd.DataFrame({"id": [1, 2, 1]}))

    assert cases == [
        FailureCase("id", None, "Unique()", 0, 1),
        FailureCase("id", None, "Unique()", 2, 1),
    ]


@dataframe_check(lambda df: df["start"] < df["end"], name="start_before_end")
class Event(Protocol):
    start: int
    end: int


def test_dataframe_check_failure_cases_hold_every_failing_row():
    df = pd.DataFrame({"start": [1, 5, 9], "end": [2, 3, 1], "note": ["x", "y", "z"]})

    cases = _failure_cases(Event, df)

    check = "dataframe_check('start_before_end')"
    assert cases == [
        FailureCase(None, None, check, 1, {"start": 5, "end": 3}),
        FailureCase(None, None, check, 2, {"start": 9, "end": 1}),
    ]


@dataframe_check(lambda df: len(df) > 1, name="has_rows")
class Rows(Protocol):
    a: int


def test_boolean_dataframe_check_failure_case_is_for_the_dataframe():
    cases = _failure_cases(Rows, pd.DataFrame({"a": [1]}))

    assert cases == [FailureCase(None, None, "dataframe_check('has_rows')")]


class Both(Protocol):
    name: str
    age: Annotated[int, Ge(0)]


def test_fail_fast_false_failure_cases_join_every_error():
    df = pd.DataFrame({"name": [None, "a"], "age": [1, -1]})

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
        DataFrame[Ints].coerce(pd.DataFrame({"a": [1.0, 1.5, 2.25]}))

    assert exc_info.value.failure_cases == [
        FailureCase("a", None, "coerce", 1, 1.5),
        FailureCase("a", None, "coerce", 2, 2.25),
    ]


class Tags(Protocol):
    tags: list[Annotated[str, Regex("[a-z]+")]]


def test_nested_failure_cases_hold_the_path_and_the_invalid_element():
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    tags = pd.Series([["a", "B"], ["c"], ["D"]], dtype=pd.ArrowDtype(pa.list_(pa.string())))

    cases = _failure_cases(Tags, pd.DataFrame({"tags": tags}))

    assert cases == [
        FailureCase("tags", "tags[]", "Regex(pattern='[a-z]+')", 0, "B"),
        FailureCase("tags", "tags[]", "Regex(pattern='[a-z]+')", 2, "D"),
    ]


def test_nested_null_failure_cases_hold_the_rows():
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    tags = pd.Series([["a", None], ["c"]], dtype=pd.ArrowDtype(pa.list_(pa.string())))

    cases = _failure_cases(Tags, pd.DataFrame({"tags": tags}))

    assert cases == [FailureCase("tags", "tags[]", "nullable", 0)]


class Levels(Protocol):
    levels: list[Literal["low", "high"]]


def test_nested_literal_failure_cases_hold_the_values_not_allowed():
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    levels = pd.Series(
        [["low"], ["mid", "high", "top"]], dtype=pd.ArrowDtype(pa.list_(pa.string()))
    )

    cases = _failure_cases(Levels, pd.DataFrame({"levels": levels}))

    assert cases == [
        FailureCase("levels", "levels[]", "literal", 1, "mid"),
        FailureCase("levels", "levels[]", "literal", 1, "top"),
    ]


def test_failure_cases_survive_pickling_the_error():
    import pickle

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Age](pd.DataFrame({"age": [-1, 1]}))

    restored = pickle.loads(pickle.dumps(exc_info.value))

    assert restored.failure_cases == [FailureCase("age", None, "Ge(value=0)", 0, -1)]


def test_failure_cases_keep_the_values_the_error_was_raised_on():
    df = pd.DataFrame({"age": [1, -2, 3]})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Age](df)

    df.loc[1, "age"] = 100

    assert exc_info.value.failure_cases == [FailureCase("age", None, "Ge(value=0)", 1, -2)]


class IntOrStr(Protocol):
    a: int | str


def test_nulls_in_a_non_optional_union_column_are_a_nullable_error():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[IntOrStr](pd.DataFrame({"a": [1, None, "x", 2.5]}))

    assert str(exc_info.value) == "Column 'a': is non-optional but contains null values"
    assert exc_info.value.failure_cases == [FailureCase("a", None, "nullable", 1)]


class OptionalIntOrStr(Protocol):
    a: int | str | None


def test_nulls_in_an_optional_union_column_pass_and_other_types_fail():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[OptionalIntOrStr](pd.DataFrame({"a": [1, None, "x", 2.5]}))

    assert exc_info.value.failure_cases == [FailureCase("a", None, "dtype", 3, 2.5)]
