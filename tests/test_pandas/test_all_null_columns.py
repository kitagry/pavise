"""Tests for optional columns that hold only nulls, in a dtype of another type (pandas)."""

from datetime import datetime
from typing import Annotated, Protocol

import pandas as pd
import pandas.testing as pdt
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame
from pavise.validators import Ge, MaxLen


class Optionals(Protocol):
    s: Annotated[str, MaxLen(3)] | None
    i: Annotated[int, Ge(0)] | None
    d: datetime | None


NULLABLE_DTYPES = ["Float64", "Int64", "boolean", "string", "datetime64[ns]", "float64", "object"]


def _all_null(dtype: str, rows: int = 2) -> pd.DataFrame:
    return pd.DataFrame({c: pd.array([None] * rows, dtype=dtype) for c in ("s", "i", "d")})


@pytest.mark.parametrize("dtype", NULLABLE_DTYPES)
def test_all_null_column_of_any_dtype_passes_an_optional_column(dtype: str):
    """There is no value of another type, as when the dtype carries no type at all"""
    df = _all_null(dtype)

    validated = DataFrame[Optionals](df)

    pdt.assert_frame_equal(pd.DataFrame(validated), df)


@pytest.mark.parametrize("dtype", NULLABLE_DTYPES)
def test_empty_column_of_any_dtype_passes_an_optional_column(dtype: str):
    assert len(DataFrame[Optionals](_all_null(dtype, rows=0))) == 0


class Required(Protocol):
    s: str


def test_all_null_column_of_another_dtype_fails_a_required_column_for_its_nulls():
    df = pd.DataFrame({"s": pd.array([None], dtype="Float64")})

    with pytest.raises(ValidationError, match="^Column 's': is non-optional but contains null"):
        DataFrame[Required](df)


def test_column_of_another_dtype_with_a_value_still_fails():
    df = pd.DataFrame({c: pd.array([None, 1.5], dtype="Float64") for c in ("s", "i", "d")})

    with pytest.raises(ValidationError, match="^Column 's': expected str, got Float64"):
        DataFrame[Optionals](df)


@pytest.mark.parametrize("dtype", NULLABLE_DTYPES)
def test_coerce_gives_an_all_null_column_the_declared_dtype(dtype: str):
    coerced = DataFrame[Optionals].coerce(_all_null(dtype))

    # A string column already holds str, so it is left as it is
    s_dtype = "string" if dtype == "string" else "object"
    assert dict(coerced.dtypes.astype(str)) == {"s": s_dtype, "i": "Int64", "d": "datetime64[ns]"}
    assert coerced.isna().all().all()


class OptionalList(Protocol):
    tags: list[str] | None


def test_all_null_column_of_any_dtype_passes_an_optional_list_column():
    df = pd.DataFrame({"tags": pd.array([None], dtype="Float64")})

    assert len(DataFrame[OptionalList](df)) == 1


class OptionalStr(Protocol):
    s: str | None


@pytest.mark.parametrize("dtype", ["Float64", "category"])
def test_coerce_fills_an_all_null_str_column_with_none(dtype: str):
    df = pd.DataFrame({"s": pd.Series([None, None], dtype=dtype)})

    assert DataFrame[OptionalStr].coerce(df)["s"].tolist() == [None, None]
