"""Tests for collecting every validation error with fail_fast=False on the pandas backend."""

from typing import Annotated, Literal, Protocol

import pandas as pd
import pytest

from pavise.checks import Key, UniqueKeys, dataframe_check
from pavise.exceptions import ValidationError, ValidationErrorGroup
from pavise.pandas import DataFrame
from pavise.validators import Ge, Le, MaxLen


class User(Protocol):
    id: int
    name: str
    age: Annotated[int, Ge(0)]


def _messages(error: ValidationErrorGroup) -> list[str]:
    return [str(e).splitlines()[0] for e in error.exceptions]


def test_fail_fast_true_is_the_default_and_raises_the_first_error():
    df = pd.DataFrame({"id": [1], "name": [None], "age": [-1]})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[User](df, fail_fast=True)

    assert type(exc_info.value) is ValidationError
    assert str(exc_info.value) == "Column 'name': is non-optional but contains null values"


def test_fail_fast_false_raises_the_errors_of_every_column():
    df = pd.DataFrame({"id": [1.5], "name": [None], "age": [-1]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[User](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'id': expected int, got float64",
        "Column 'name': is non-optional but contains null values",
        "Column 'age': values must be >= 0",
    ]


def test_fail_fast_false_raises_a_group_for_a_single_error():
    df = pd.DataFrame({"id": [1], "name": ["a"], "age": [-1]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[User](df, fail_fast=False)

    assert _messages(exc_info.value) == ["Column 'age': values must be >= 0"]


def test_fail_fast_false_passes_valid_data():
    df = pd.DataFrame({"id": [1], "name": ["a"], "age": [1]})

    assert len(DataFrame[User](df, fail_fast=False)) == 1


def test_fail_fast_false_reports_a_missing_column_and_checks_the_others():
    df = pd.DataFrame({"name": [None], "age": [1]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[User](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'id': missing",
        "Column 'name': is non-optional but contains null values",
    ]


class Bounded(Protocol):
    value: Annotated[int, Ge(0), Le(10)]
    code: Annotated[str, MaxLen(2)]


def test_fail_fast_false_runs_every_validator_of_a_column():
    df = pd.DataFrame({"value": [-1, 11], "code": ["abc", "a"]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Bounded](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'value': values must be >= 0",
        "Column 'value': values must be <= 10",
        "Column 'code': contains strings longer than maximum length",
    ]


def test_fail_fast_false_skips_the_validators_of_a_column_with_the_wrong_type():
    """Validators of a column of another type would only report noise or fail themselves"""
    df = pd.DataFrame({"value": [-1.5], "code": ["a"]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Bounded](df, fail_fast=False)

    assert _messages(exc_info.value) == ["Column 'value': expected int, got float64"]


def test_fail_fast_false_reports_extra_columns_in_strict_mode():
    df = pd.DataFrame({"id": [1], "name": [None], "age": [1], "extra": [0]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[User](df, strict=True, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'name': is non-optional but contains null values",
        "Strict mode: unexpected columns ['extra']",
    ]


class Indexed(Protocol):
    __index__: Annotated[int, Ge(0)]
    name: str


def test_fail_fast_false_reports_the_index_and_the_columns():
    df = pd.DataFrame({"name": [None]}, index=[-1])

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Indexed](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'Index': values must be >= 0",
        "Column 'name': is non-optional but contains null values",
    ]


class RangedIndex(Protocol):
    __index__: Annotated[int, Ge(5), Le(0)]
    name: str


def test_fail_fast_false_runs_every_validator_of_the_index():
    df = pd.DataFrame({"name": ["a", "b"]}, index=[0, 1])

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[RangedIndex](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'Index': values must be >= 5",
        "Column 'Index': values must be <= 0",
    ]


class RangedMultiIndex(Protocol):
    __index__: Annotated[tuple[int, int], Ge(5)]
    name: str


def test_fail_fast_false_runs_the_validators_of_every_index_level():
    index = pd.MultiIndex.from_tuples([(0, 1)])
    df = pd.DataFrame({"name": ["a"]}, index=index)

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[RangedMultiIndex](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'Index level 0': values must be >= 5",
        "Column 'Index level 1': values must be >= 5",
    ]


@dataframe_check(lambda df: df["start"] < df["end"], name="start_before_end")
@dataframe_check(lambda df: df["start"] >= 0, name="start_not_negative")
class Event(UniqueKeys[Key[Literal["id"]]], Protocol):
    id: int
    start: int
    end: int


def test_fail_fast_false_runs_every_dataframe_check():
    df = pd.DataFrame({"id": [1, 1], "start": [-1, 5], "end": [0, 3]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Event](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Columns ('id',) must be unique, found 1 duplicate key",
        "DataFrame check 'start_before_end' failed",
        "DataFrame check 'start_not_negative' failed",
    ]


def test_fail_fast_false_skips_dataframe_checks_after_a_column_error():
    """A check function may read any column, so it only runs on frames whose columns pass"""
    df = pd.DataFrame({"id": [1, 1], "start": [0.5, 1.5], "end": [0, 3]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Event](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'start': expected int, got float64",
        "Columns ('id',) must be unique, found 1 duplicate key",
    ]


def test_fail_fast_false_skips_a_unique_key_with_a_failed_column():
    df = pd.DataFrame({"id": [0.5, 0.5], "start": [0, 1], "end": [1, 2]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Event](df, fail_fast=False)

    assert _messages(exc_info.value) == ["Column 'id': expected int, got float64"]


class Coerced(Protocol):
    a: int
    b: int
    c: Annotated[int, Ge(0)]


def test_coerce_fail_fast_false_raises_conversion_and_validation_errors():
    df = pd.DataFrame({"a": [1.5], "b": [1.0], "c": [-1.0]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Coerced].coerce(df, fail_fast=False)

    # The column that cannot be converted is reported once, not again as of the wrong type
    assert _messages(exc_info.value) == [
        "Column 'a': cannot coerce float64 to int without losing values",
        "Column 'c': values must be >= 0",
    ]


def test_coerce_fails_fast_by_default():
    df = pd.DataFrame({"a": [1.5], "b": [1.0], "c": [-1.0]})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Coerced].coerce(df)

    assert type(exc_info.value) is ValidationError
