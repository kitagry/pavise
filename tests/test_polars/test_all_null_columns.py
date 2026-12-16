"""Tests for optional columns that hold only nulls (polars)."""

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


DTYPES = [pl.Float64, pl.Int64, pl.Boolean, pl.String, pl.Datetime, pl.Duration, pl.Null]


def _all_null(dtype: type[pl.DataType], rows: int = 2) -> pl.DataFrame:
    return pl.DataFrame({c: pl.Series([None] * rows, dtype=dtype) for c in ("s", "i", "d", "lit")})


@pytest.mark.parametrize("rows", [2, 0])
def test_all_null_column_of_null_dtype_passes_an_optional_column(rows: int):
    """pl.Null is the dtype polars gives a column without values"""
    df = _all_null(pl.Null, rows)

    assert_frame_equal(DataFrame[Optionals](df), df)


@pytest.mark.parametrize(
    ("column", "dtype", "message"),
    [
        ("s", pl.Float64, "expected str, got Float64"),
        ("s", pl.Int64, "expected str, got Int64"),
        ("i", pl.String, "expected int, got String"),
        ("d", pl.Float64, "expected datetime, got Float64"),
    ],
)
def test_all_null_column_of_another_type_fails(column: str, dtype: type[pl.DataType], message: str):
    """DataFrame[S] promises the columns' types, which such a column would not keep"""
    df = _all_null(pl.Null).with_columns(pl.Series(column, [None, None], dtype=dtype))

    with pytest.raises(ValidationError, match=f"^Column '{column}': {message}"):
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


def test_all_null_column_of_null_dtype_passes_an_optional_list_column():
    df = pl.DataFrame({"tags": pl.Series([None], dtype=pl.Null)})

    assert DataFrame[OptionalList](df).height == 1


def test_all_null_column_of_another_type_fails_an_optional_list_column():
    df = pl.DataFrame({"tags": pl.Series([None], dtype=pl.Float64)})

    with pytest.raises(ValidationError, match="^Column 'tags': expected list"):
        DataFrame[OptionalList](df)


class Required(Protocol):
    s: str


@pytest.mark.parametrize("dtype", DTYPES)
def test_coerce_reports_the_nulls_of_an_all_null_required_column(dtype: type[pl.DataType]):
    """As for a column of pl.Null, whatever dtype the nulls were given"""
    df = pl.DataFrame({"s": pl.Series([None], dtype=dtype)})

    with pytest.raises(ValidationError, match="^Column 's': is non-optional but contains null"):
        DataFrame[Required].coerce(df)


def test_coerce_rebuilds_an_all_null_optional_list_column():
    df = pl.DataFrame({"tags": pl.Series([None, None], dtype=pl.Float64)})

    coerced = DataFrame[OptionalList].coerce(df)

    assert coerced.schema["tags"] == pl.List(pl.String)
    assert coerced["tags"].null_count() == 2
