"""Tests for hiding the values of Sensitive columns from errors on the polars backend."""

import traceback
from typing import Annotated, Literal, Protocol

import polars as pl
import pytest

from pavise.checks import Key, UniqueKeys, dataframe_check
from pavise.exceptions import HIDDEN, FailureCase, ValidationError, ValidationErrorGroup
from pavise.polars import DataFrame, LazyFrame, collect_all
from pavise.types import Sensitive
from pavise.validators import Ge, Regex

SECRET = "bob-at-example.com"
FRACTION = 12345.5
VALID_EMAIL = "alice@example.com"


def _shown(error: BaseException) -> str:
    """Everything a logger or error tracker would print for the error."""
    return "".join(traceback.format_exception(error))


class User(Protocol):
    email: Annotated[str, Regex(r".+@.+"), Sensitive()]
    age: Annotated[int, Ge(0)]


def test_validator_error_hides_the_values_of_a_sensitive_column():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[User](pl.DataFrame({"email": [VALID_EMAIL, SECRET], "age": [1, 2]}))

    error = exc_info.value
    assert SECRET not in _shown(error)
    # polars has no index: rows are numbers, which are never hidden
    assert "Row 1: <hidden>" in str(error)
    assert error.invalid_samples == [(1, HIDDEN)]
    assert error.failure_cases == [FailureCase("email", None, error.check, 1, HIDDEN)]


def test_errors_of_other_columns_keep_their_values():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[User](pl.DataFrame({"email": [VALID_EMAIL], "age": [-1]}))

    assert exc_info.value.failure_cases == [FailureCase("age", None, "Ge(value=0)", 0, -1)]


@dataframe_check(lambda df: df["age"] < 100)
class Checked(User, Protocol): ...


def test_dataframe_check_hides_only_the_sensitive_columns_of_the_rows():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Checked](pl.DataFrame({"email": [VALID_EMAIL], "age": [120]}))

    assert VALID_EMAIL not in _shown(exc_info.value)
    assert exc_info.value.failure_cases[0].value == {"email": HIDDEN, "age": 120}


class UniqueEmail(User, UniqueKeys[Key[Literal["email", "age"]]], Protocol): ...


def test_unique_key_hides_the_sensitive_columns_of_the_keys():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[UniqueEmail](pl.DataFrame({"email": [VALID_EMAIL] * 2, "age": [1, 1]}))

    assert VALID_EMAIL not in _shown(exc_info.value)
    assert [case.value for case in exc_info.value.failure_cases] == [
        {"email": HIDDEN, "age": 1}
    ] * 2


class Address(Protocol):
    zip: Annotated[str, Regex(r"\d+")]


class Addressed(Protocol):
    address: Annotated[Address, Sensitive()]


def test_nested_errors_of_a_sensitive_column_are_hidden():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Addressed](pl.DataFrame({"address": [{"zip": SECRET}]}))

    assert SECRET not in _shown(exc_info.value)
    assert [case.value for case in exc_info.value.failure_cases] == [HIDDEN]


def test_every_error_of_a_group_is_hidden():
    with pytest.raises(ValidationErrorGroup) as exc_info:
        DataFrame[User](pl.DataFrame({"email": [SECRET], "age": [-1]}), fail_fast=False)

    assert SECRET not in _shown(exc_info.value)
    assert [case.value for case in exc_info.value.failure_cases] == [HIDDEN, -1]


def test_coerce_errors_of_a_sensitive_column_are_hidden():
    class Schema(Protocol):
        amount: Annotated[int, Sensitive()]

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema].coerce(pl.DataFrame({"amount": [1.0, FRACTION]}))

    assert "12345.5" not in _shown(exc_info.value)
    assert exc_info.value.failure_cases == [FailureCase("amount", None, "coerce", 1, HIDDEN)]


def test_lazyframe_collect_hides_the_values():
    lf = LazyFrame[User](pl.LazyFrame({"email": [SECRET], "age": [1]}))

    with pytest.raises(ValidationError) as exc_info:
        lf.collect()

    assert SECRET not in _shown(exc_info.value)


def test_collect_all_hides_the_values():
    lf = LazyFrame[User](pl.LazyFrame({"email": [SECRET], "age": [1]}))

    with pytest.raises(ValidationError) as exc_info:
        collect_all([lf])

    assert SECRET not in _shown(exc_info.value)
