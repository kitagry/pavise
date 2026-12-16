"""Tests for optional columns that hold only nulls, in a dtype of another type (polars)."""

from datetime import datetime
from typing import Annotated, Literal, Protocol

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame
from pavise.validators import Ge, MaxLen


class Optionals(Protocol):
    s: Annotated[str, MaxLen(3)] | None
    i: Annotated[int, Ge(0)] | None
    d: datetime | None
    lit: Literal["a", "b"] | None


DTYPES = [pl.Float64, pl.Int64, pl.Boolean, pl.String, pl.Datetime, pl.Null]


def _all_null(dtype: type[pl.DataType], rows: int = 2) -> pl.DataFrame:
    return pl.DataFrame({c: pl.Series([None] * rows, dtype=dtype) for c in ("s", "i", "d", "lit")})


@pytest.mark.parametrize("dtype", DTYPES)
def test_all_null_column_of_any_dtype_passes_an_optional_column(dtype: type[pl.DataType]):
    """There is no value of another type, as for a column of pl.Null"""
    df = _all_null(dtype)

    assert_frame_equal(DataFrame[Optionals](df), df)


@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_column_of_any_dtype_passes_an_optional_column(dtype: type[pl.DataType]):
    assert DataFrame[Optionals](_all_null(dtype, rows=0)).height == 0


class Required(Protocol):
    s: str


def test_all_null_column_of_another_dtype_still_fails_a_required_column():
    df = pl.DataFrame({"s": pl.Series([None], dtype=pl.Float64)})

    with pytest.raises(ValidationError, match="^Column 's': expected str, got Float64"):
        DataFrame[Required](df)


def test_column_of_another_dtype_with_a_value_still_fails():
    df = pl.DataFrame({"s": [None, 1.5], "i": [None, 1], "d": [None, 1], "lit": [None, "a"]})

    with pytest.raises(ValidationError, match="^Column 's': expected str, got Float64"):
        DataFrame[Optionals](df)


@pytest.mark.parametrize("dtype", DTYPES)
def test_coerce_gives_an_all_null_column_the_declared_dtype(dtype: type[pl.DataType]):
    coerced = DataFrame[Optionals].coerce(_all_null(dtype))

    assert coerced.schema["s"] == pl.String
    assert coerced.schema["i"] == pl.Int64
    assert coerced.schema["d"] == pl.Datetime
    assert coerced.null_count().row(0) == (2, 2, 2, 2)


class OptionalList(Protocol):
    tags: list[str] | None


def test_all_null_column_of_any_dtype_passes_an_optional_list_column():
    df = pl.DataFrame({"tags": pl.Series([None], dtype=pl.Float64)})

    assert DataFrame[OptionalList](df).height == 1
