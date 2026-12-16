"""Tests for hiding the values of Sensitive columns from errors on the pandas backend."""

import pickle
import traceback
from typing import Annotated, Literal, Protocol

import pandas as pd
import pyarrow as pa
import pytest

from pavise.checks import Key, UniqueKeys, dataframe_check
from pavise.exceptions import HIDDEN, FailureCase, ValidationError, ValidationErrorGroup
from pavise.pandas import DataFrame
from pavise.types import NotRequiredColumn, Sensitive
from pavise.validators import Ge, Regex

SECRET = "bob-at-example.com"
FRACTION = 12345.5
VALID_EMAIL = "alice@example.com"


def _error(schema: type, df: pd.DataFrame, **kwargs: bool) -> ValidationError:
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[schema](df, **kwargs)
    return exc_info.value


def _shown(error: BaseException) -> str:
    """Everything a logger or error tracker would print for the error."""
    return "".join(traceback.format_exception(error))


class User(Protocol):
    email: Annotated[str, Regex(r".+@.+"), Sensitive()]
    age: Annotated[int, Ge(0)]


def test_validator_error_hides_the_values_of_a_sensitive_column():
    error = _error(User, pd.DataFrame({"email": [VALID_EMAIL, SECRET], "age": [1, 2]}))

    assert SECRET not in _shown(error)
    assert "Row 1: <hidden>" in str(error)
    assert error.invalid_samples == [(1, HIDDEN)]
    assert error.failure_cases == [FailureCase("email", None, error.check, 1, HIDDEN)]


def test_errors_of_other_columns_keep_their_values():
    error = _error(User, pd.DataFrame({"email": [VALID_EMAIL], "age": [-1]}))

    assert "Row 0: -1" in str(error)
    assert error.failure_cases == [FailureCase("age", None, "Ge(value=0)", 0, -1)]


class Email(Protocol):
    email: Annotated[int, Sensitive()]


def test_type_error_hides_the_values_of_a_sensitive_column():
    error = _error(Email, pd.DataFrame({"email": [1, SECRET]}, dtype=object))

    assert SECRET not in _shown(error)
    assert error.failure_cases == [FailureCase("email", None, "dtype", 1, HIDDEN)]


def test_null_values_of_a_sensitive_column_are_hidden_too():
    error = _error(Email, pd.DataFrame({"email": [1.0, None]}))

    assert error.failure_cases == [FailureCase("email", None, "nullable", 1, HIDDEN)]


def test_sensitive_can_be_written_inside_optional_and_not_required_columns():
    class Schema(Protocol):
        a: Annotated[str, Regex(r".+@.+"), Sensitive()] | None
        b: NotRequiredColumn[Annotated[str, Regex(r".+@.+"), Sensitive()]]

    error = _error(
        Schema, pd.DataFrame({"a": [None, SECRET], "b": [SECRET, None]}), fail_fast=False
    )

    assert SECRET not in _shown(error)
    assert [case.value for case in error.failure_cases] == [HIDDEN, HIDDEN]


def test_sensitive_property_column_is_hidden():
    class Schema(Protocol):
        @property
        def email(self) -> Annotated[str, Regex(r".+@.+"), Sensitive()]: ...

    error = _error(Schema, pd.DataFrame({"email": [SECRET]}))

    assert SECRET not in _shown(error)


class Indexed(Protocol):
    __index__: Annotated[str, "user_id", Sensitive()]
    age: Annotated[int, Ge(0)]


def test_sensitive_index_hides_the_row_labels_of_every_error():
    df = pd.DataFrame({"age": [1, -1]}, index=pd.Index(["alice", SECRET], name="user_id"))

    error = _error(Indexed, df)

    assert SECRET not in _shown(error)
    assert "Row <hidden>: -1" in str(error)
    assert error.invalid_samples == [(HIDDEN, -1)]
    assert error.failure_cases == [FailureCase("age", None, "Ge(value=0)", HIDDEN, -1)]


def test_sensitive_index_hides_its_own_values():
    class Schema(Protocol):
        __index__: Annotated[str, Regex(r"[a-z]+"), Sensitive()]

    error = _error(Schema, pd.DataFrame({"a": [1]}, index=[SECRET]))

    assert SECRET not in _shown(error)
    assert error.failure_cases == [
        FailureCase("__index__", None, error.check, HIDDEN, HIDDEN),
    ]


def test_row_labels_are_shown_when_the_index_is_not_sensitive():
    df = pd.DataFrame({"email": [SECRET], "age": [1]}, index=["row-a"])

    error = _error(User, df)

    assert "Row row-a: <hidden>" in str(error)


@dataframe_check(lambda df: df["age"] < 100)
class Checked(User, Protocol): ...


def test_dataframe_check_hides_only_the_sensitive_columns_of_the_rows():
    error = _error(Checked, pd.DataFrame({"email": [VALID_EMAIL], "age": [120]}))

    assert VALID_EMAIL not in _shown(error)
    assert "Row 0: {'email': <hidden>, 'age': 120}" in str(error)
    assert error.failure_cases[0].value == {"email": HIDDEN, "age": 120}


class UniqueEmail(User, UniqueKeys[Key[Literal["email", "age"]]], Protocol): ...


def test_unique_key_hides_the_sensitive_columns_of_the_keys():
    df = pd.DataFrame({"email": [VALID_EMAIL] * 2, "age": [1, 1]})

    error = _error(UniqueEmail, df)

    assert VALID_EMAIL not in _shown(error)
    assert "{'email': <hidden>, 'age': 1}: rows [0, 1]" in str(error)
    assert error.invalid_samples == [
        (0, {"email": HIDDEN, "age": 1}),
        (1, {"email": HIDDEN, "age": 1}),
    ]
    assert [case.value for case in error.failure_cases] == [{"email": HIDDEN, "age": 1}] * 2


class Address(Protocol):
    zip: Annotated[str, Regex(r"\d+")]


class Addressed(Protocol):
    address: Annotated[Address, Sensitive()]


def test_nested_errors_of_a_sensitive_column_are_hidden():
    address = pd.Series([{"zip": SECRET}], dtype=pd.ArrowDtype(pa.struct([("zip", pa.string())])))

    error = _error(Addressed, pd.DataFrame({"address": address}))

    assert SECRET not in _shown(error)
    assert error.failure_cases == [FailureCase("address", "address.zip", error.check, 0, HIDDEN)]


def test_sensitive_inside_a_struct_is_rejected():
    class Inner(Protocol):
        zip: Annotated[str, Sensitive()]

    class Schema(Protocol):
        address: Inner

    address = pd.Series([{"zip": "1"}], dtype=pd.ArrowDtype(pa.struct([("zip", pa.string())])))

    error = _error(Schema, pd.DataFrame({"address": address}))

    assert "Sensitive() can only be used on a column" in str(error)


def test_every_error_of_a_group_is_hidden():
    df = pd.DataFrame({"email": [SECRET], "age": [-1]})

    error = _error(User, df, fail_fast=False)

    assert isinstance(error, ValidationErrorGroup)
    assert SECRET not in _shown(error)
    assert [case.value for case in error.failure_cases] == [HIDDEN, -1]


def test_coerce_errors_of_a_sensitive_column_are_hidden():
    class Schema(Protocol):
        amount: Annotated[int, Sensitive()]

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema].coerce(pd.DataFrame({"amount": [1.0, FRACTION]}))

    assert "12345.5" not in _shown(exc_info.value)
    assert exc_info.value.failure_cases == [FailureCase("amount", None, "coerce", 1, HIDDEN)]


def test_hidden_values_stay_hidden_after_pickling():
    error = _error(User, pd.DataFrame({"email": [SECRET], "age": [1]}))

    loaded = pickle.loads(pickle.dumps(error))

    assert SECRET not in _shown(loaded)
    assert loaded.failure_cases[0].value is HIDDEN


def test_sensitive_columns_are_validated_as_usual():
    df = pd.DataFrame({"email": [VALID_EMAIL], "age": [1]})

    pd.testing.assert_frame_equal(DataFrame[User](df), df)


class IntIndexed(Protocol):
    __index__: Annotated[int, "user_id", Ge(0), Sensitive()]
    email: Annotated[str, Sensitive()]


def test_make_empty_and_strategies_ignore_sensitive():
    from hypothesis import given, settings

    from pavise.strategies import pandas as strategies

    assert DataFrame[IntIndexed].make_empty().index.name == "user_id"

    @given(strategies.dataframes(IntIndexed, min_rows=1, max_rows=5))
    @settings(max_examples=5)
    def check(df: DataFrame[IntIndexed]) -> None:
        assert df.index.name == "user_id"
        assert (df.index >= 0).all()

    check()


def test_sensitive_may_come_before_the_index_name():
    class Schema(Protocol):
        __index__: Annotated[str, Sensitive(), "user_id"]

    df = pd.DataFrame({"a": [1]}, index=pd.Index(["x"], name="user_id"))

    pd.testing.assert_frame_equal(DataFrame[Schema](df), df)
