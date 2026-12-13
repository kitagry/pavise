"""Tests for how errors of the index are reported on the pandas backend."""

from typing import Annotated, Any, Protocol

import numpy as np
import pandas as pd
import pytest

from pavise.exceptions import FailureCase, ValidationError
from pavise.pandas import DataFrame
from pavise.validators import Ge


def _error(schema: type, df: pd.DataFrame) -> ValidationError:
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[schema](df)
    return exc_info.value


class NonNegative(Protocol):
    __index__: Annotated[int, Ge(0)]
    a: int


def test_index_validator_error_names_the_index_and_its_row_labels():
    error = _error(NonNegative, pd.DataFrame({"a": [1, 2, 3]}, index=[10, -5, 7]))

    assert str(error) == (
        "Index: values must be >= 0\n\nSample invalid values (showing first 1 of 1):\n  Row -5: -5"
    )
    assert error.column_name == "__index__"
    assert error.failure_cases == [FailureCase("__index__", None, "Ge(value=0)", -5, -5)]


class IntIndex(Protocol):
    __index__: int
    a: int


def test_index_dtype_error_names_the_index_and_the_invalid_labels():
    error = _error(IntIndex, pd.DataFrame({"a": [1, 2]}, index=pd.Index([1, "x"], dtype=object)))

    assert str(error).splitlines()[0] == "Index: expected int, got object"
    assert error.column_name == "__index__"
    assert error.failure_cases == [FailureCase("__index__", None, "dtype", "x", "x")]


def test_index_null_error_names_the_index_and_the_null_labels():
    error = _error(IntIndex, pd.DataFrame({"a": [1, 2]}, index=pd.Index([1.0, np.nan])))

    assert str(error) == "Index: is non-optional but contains null values"
    assert error.column_name == "__index__"
    [case] = error.failure_cases
    assert (case.column, case.check, case.value) == ("__index__", "nullable", None)
    assert np.isnan(case.row)


class NamedIndex(Protocol):
    __index__: Annotated[int, "user_id"]
    a: int


def test_index_name_error_names_the_index():
    error = _error(NamedIndex, pd.DataFrame({"a": [1]}))

    assert str(error) == "Index: name expected 'user_id', got None"
    assert error.failure_cases == [FailureCase("__index__", None, "index_name")]


class Keyed(Protocol):
    __index__: Annotated[tuple[int, str], ("id", "key"), Ge(0)]
    a: int


def test_multiindex_names_error_names_the_index():
    index = pd.MultiIndex.from_tuples([(1, "x")], names=["id", "other"])

    error = _error(Keyed, pd.DataFrame({"a": [1]}, index=index))

    assert str(error) == "Index: names expected ('id', 'key'), got ('id', 'other')"
    assert error.column_name == "__index__"


def test_multiindex_shape_error_names_the_index():
    error = _error(Keyed, pd.DataFrame({"a": [1]}))

    assert str(error) == "Index: expected MultiIndex with 2 levels, got RangeIndex"
    assert error.column_name == "__index__"


def test_multiindex_level_dtype_error_names_the_level():
    index = pd.MultiIndex.from_tuples([(1.5, "y")], names=["id", "key"])

    error = _error(Keyed, pd.DataFrame({"a": [1]}, index=index))

    assert str(error).splitlines()[0] == "Index level 0 ('id'): expected int, got float64"
    assert error.column_name == "__index__"


def test_multiindex_level_null_error_names_the_level():
    index = pd.MultiIndex.from_arrays([[1, 2], ["x", None]], names=["id", "key"])

    error = _error(Keyed, pd.DataFrame({"a": [1, 2]}, index=index))

    assert str(error) == "Index level 1 ('key'): is non-optional but contains null values"
    assert error.column_name == "__index__"


class NumberedLevels(Protocol):
    __index__: Annotated[tuple[int, int], Ge(0)]
    a: int


def test_multiindex_level_validator_error_names_the_level_and_row_labels():
    index = pd.MultiIndex.from_tuples([(1, 2), (-1, 3)])

    error = _error(NumberedLevels, pd.DataFrame({"a": [1, 2]}, index=index))

    assert str(error).splitlines()[0] == "Index level 0: values must be >= 0"
    assert error.column_name == "__index__"
    assert error.failure_cases == [FailureCase("__index__", None, "Ge(value=0)", (-1, 3), -1)]


class AnyIndex(Protocol):
    __index__: Any
    a: int


def test_null_in_a_level_of_a_multiindex_fails_a_non_optional_scalar_index_type():
    index = pd.MultiIndex.from_arrays([[1, np.nan], ["x", "y"]])

    error = _error(AnyIndex, pd.DataFrame({"a": [1, 2]}, index=index))

    assert str(error) == "Index: is non-optional but contains null values"
    [case] = error.failure_cases
    assert (case.column, case.check, case.value) == ("__index__", "nullable", None)
