"""Tests for collecting every validation error with fail_fast=False on the polars backend."""

import asyncio
import copy
import importlib.util
import pickle
from collections.abc import Callable
from typing import Annotated, Literal, Protocol

import polars as pl
import pytest

from pavise.checks import Key, UniqueKeys, dataframe_check
from pavise.exceptions import ValidationError, ValidationErrorGroup
from pavise.polars import DataFrame, LazyFrame, collect_all, collect_all_async
from pavise.validators import Ge, Le, MaxLen


class User(Protocol):
    id: int
    name: str
    age: Annotated[int, Ge(0)]


def _messages(error: ValidationErrorGroup) -> list[str]:
    return [str(e).splitlines()[0] for e in error.exceptions]


def test_fail_fast_true_is_the_default_and_raises_the_first_error():
    df = pl.DataFrame({"id": [1], "name": pl.Series([None], dtype=pl.String), "age": [-1]})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[User](df, fail_fast=True)

    assert type(exc_info.value) is ValidationError
    assert str(exc_info.value) == "Column 'name': is non-optional but contains null values"


def test_fail_fast_false_raises_the_errors_of_every_column():
    df = pl.DataFrame({"id": [1.5], "name": pl.Series([None], dtype=pl.String), "age": [-1]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[User](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'id': expected int, got Float64",
        "Column 'name': is non-optional but contains null values",
        "Column 'age': values must be >= 0",
    ]


def test_fail_fast_false_raises_a_group_for_a_single_error():
    df = pl.DataFrame({"id": [1], "name": ["a"], "age": [-1]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[User](df, fail_fast=False)

    assert _messages(exc_info.value) == ["Column 'age': values must be >= 0"]


def test_fail_fast_false_passes_valid_data():
    df = pl.DataFrame({"id": [1], "name": ["a"], "age": [1]})

    assert len(DataFrame[User](df, fail_fast=False)) == 1


def test_fail_fast_false_reports_a_missing_column_and_checks_the_others():
    df = pl.DataFrame({"name": pl.Series([None], dtype=pl.String), "age": [1]})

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
    df = pl.DataFrame({"value": [-1, 11], "code": ["abc", "a"]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Bounded](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'value': values must be >= 0",
        "Column 'value': values must be <= 10",
        "Column 'code': contains strings longer than maximum length",
    ]


def test_fail_fast_false_skips_the_validators_of_a_column_with_the_wrong_type():
    """Validators of a column of another type would only report noise or fail themselves"""
    df = pl.DataFrame({"value": [-1.5], "code": ["a"]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Bounded](df, fail_fast=False)

    assert _messages(exc_info.value) == ["Column 'value': expected int, got Float64"]


def test_fail_fast_false_reports_extra_columns_in_strict_mode():
    df = pl.DataFrame(
        {"id": [1], "name": pl.Series([None], dtype=pl.String), "age": [1], "extra": [0]}
    )

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[User](df, strict=True, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'name': is non-optional but contains null values",
        "Strict mode: unexpected columns ['extra']",
    ]


@dataframe_check(lambda df: df["start"] < df["end"], name="start_before_end")
@dataframe_check(lambda df: df["start"] >= 0, name="start_not_negative")
class Event(UniqueKeys[Key[Literal["id"]]], Protocol):
    id: int
    start: int
    end: int


def test_fail_fast_false_runs_every_dataframe_check():
    df = pl.DataFrame({"id": [1, 1], "start": [-1, 5], "end": [0, 3]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Event](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Columns ('id',) must be unique, found 1 duplicate key",
        "DataFrame check 'start_before_end' failed",
        "DataFrame check 'start_not_negative' failed",
    ]


def test_fail_fast_false_skips_dataframe_checks_after_a_column_error():
    """A check function may read any column, so it only runs on frames whose columns pass"""
    df = pl.DataFrame({"id": [1, 1], "start": [0.5, 1.5], "end": [0, 3]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Event](df, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'start': expected int, got Float64",
        "Columns ('id',) must be unique, found 1 duplicate key",
    ]


def test_fail_fast_false_skips_a_unique_key_with_a_failed_column():
    df = pl.DataFrame({"id": [0.5, 0.5], "start": [0, 1], "end": [1, 2]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Event](df, fail_fast=False)

    assert _messages(exc_info.value) == ["Column 'id': expected int, got Float64"]


def _invalid_users() -> pl.LazyFrame:
    return pl.LazyFrame({"id": [1], "name": pl.Series([None], dtype=pl.String), "age": [-1]})


USER_VALUE_ERRORS = [
    "Column 'name': is non-optional but contains null values",
    "Column 'age': values must be >= 0",
]


def test_lazyframe_fail_fast_false_raises_every_schema_error():
    lf = pl.LazyFrame({"id": [1.5], "age": ["a"]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        LazyFrame[User](lf, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'id': expected int, got Float64",
        "Column 'name': missing",
        "Column 'age': expected int, got String",
    ]


class TwoBounds(Protocol):
    a: Annotated[Literal[1, 2] | None, Ge(0), Le(5)]


def test_lazyframe_fail_fast_false_raises_every_bound_error_as_dataframe_does():
    df = pl.DataFrame({"a": pl.Series([None], dtype=pl.Null)})

    with pytest.raises(ValidationErrorGroup) as frame_info:
        DataFrame[TwoBounds](df, fail_fast=False)
    with pytest.raises(ValidationErrorGroup) as lazy_info:
        LazyFrame[TwoBounds](df.lazy(), fail_fast=False)

    assert (
        _messages(lazy_info.value)
        == _messages(frame_info.value)
        == [
            "Column 'a': Ge requires a numeric or temporal column, got Null",
            "Column 'a': Le requires a numeric or temporal column, got Null",
        ]
    )


def test_lazyframe_fail_fast_false_reports_extra_columns_in_strict_mode():
    lf = pl.LazyFrame({"id": [1.5], "name": ["a"], "age": [1], "extra": [0]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        LazyFrame[User](lf, strict=True, fail_fast=False)

    assert _messages(exc_info.value) == [
        "Column 'id': expected int, got Float64",
        "Strict mode: unexpected columns ['extra']",
    ]


def test_lazyframe_collect_fails_fast_by_default():
    with pytest.raises(ValidationError) as exc_info:
        LazyFrame[User](_invalid_users()).collect()

    assert type(exc_info.value) is ValidationError


def test_lazyframe_fail_fast_false_collect_raises_every_value_error():
    lf = LazyFrame[User](_invalid_users(), fail_fast=False)

    with pytest.raises(ValidationErrorGroup) as exc_info:
        lf.collect()

    assert _messages(exc_info.value) == USER_VALUE_ERRORS


def test_lazyframe_fail_fast_false_fetch_blocking_raises_every_value_error():
    query = LazyFrame[User](_invalid_users(), fail_fast=False).collect(background=True)

    with pytest.raises(ValidationErrorGroup) as exc_info:
        query.fetch_blocking()

    assert _messages(exc_info.value) == USER_VALUE_ERRORS


def test_lazyframe_fail_fast_false_collect_async_raises_every_value_error():
    lf = LazyFrame[User](_invalid_users(), fail_fast=False)

    async def collect() -> None:
        await lf.collect_async()

    with pytest.raises(ValidationErrorGroup) as exc_info:
        asyncio.run(collect())

    assert _messages(exc_info.value) == USER_VALUE_ERRORS


@pytest.mark.skipif(importlib.util.find_spec("gevent") is None, reason="gevent is not installed")
def test_lazyframe_fail_fast_false_gevent_get_raises_every_value_error():
    lf = LazyFrame[User](_invalid_users(), fail_fast=False)

    with pytest.raises(ValidationErrorGroup) as exc_info:
        lf.collect_async(gevent=True).get()

    assert _messages(exc_info.value) == USER_VALUE_ERRORS


@pytest.mark.skipif(
    not hasattr(pl.LazyFrame, "profile"), reason="polars 2.0 removed LazyFrame.profile"
)
def test_lazyframe_fail_fast_false_profile_raises_every_value_error():
    # polars raises "no data to time" when profiling a query without nodes
    lf = LazyFrame[User](_invalid_users().sort("id"), fail_fast=False)

    with pytest.raises(ValidationErrorGroup) as exc_info:
        lf.profile()

    assert _messages(exc_info.value) == USER_VALUE_ERRORS


def test_collect_all_raises_every_value_error_of_a_fail_fast_false_input():
    lazy_frames = [pl.LazyFrame({"x": [1]}), LazyFrame[User](_invalid_users(), fail_fast=False)]

    with pytest.raises(ValidationErrorGroup) as exc_info:
        collect_all(lazy_frames)

    assert _messages(exc_info.value) == USER_VALUE_ERRORS


def test_collect_all_async_raises_every_value_error_of_a_fail_fast_false_input():
    lf = LazyFrame[User](_invalid_users(), fail_fast=False)

    async def collect() -> None:
        await collect_all_async([lf])

    with pytest.raises(ValidationErrorGroup) as exc_info:
        asyncio.run(collect())

    assert _messages(exc_info.value) == USER_VALUE_ERRORS


@pytest.mark.parametrize(
    "duplicate",
    [
        pytest.param(lambda lf: lf.clone(), id="clone"),
        pytest.param(copy.copy, id="copy"),
        pytest.param(copy.deepcopy, id="deepcopy"),
        pytest.param(lambda lf: pickle.loads(pickle.dumps(lf)), id="pickle"),
    ],
)
def test_lazyframe_copies_keep_fail_fast(duplicate: Callable[[LazyFrame[User]], LazyFrame[User]]):
    lf = LazyFrame[User](_invalid_users(), fail_fast=False)

    with pytest.raises(ValidationErrorGroup):
        duplicate(lf).collect()


def test_lazyframe_pickle_keeps_fail_fast_true():
    lf = LazyFrame[User](_invalid_users())

    with pytest.raises(ValidationError) as exc_info:
        pickle.loads(pickle.dumps(lf)).collect()

    assert type(exc_info.value) is ValidationError


class Coerced(Protocol):
    a: int
    b: int
    c: Annotated[int, Ge(0)]


def test_coerce_fail_fast_false_raises_conversion_and_validation_errors():
    df = pl.DataFrame({"a": [1.5], "b": [1.0], "c": [-1.0]})

    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[Coerced].coerce(df, fail_fast=False)

    # The column that cannot be converted is reported once, not again as of the wrong type
    assert _messages(exc_info.value) == [
        "Column 'a': cannot coerce Float64 to int without losing values",
        "Column 'c': values must be >= 0",
    ]


def test_coerce_fails_fast_by_default():
    df = pl.DataFrame({"a": [1.5], "b": [1.0], "c": [-1.0]})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Coerced].coerce(df)

    assert type(exc_info.value) is ValidationError
