"""Tests for the integer width and time zone markers on the polars backend."""

import re
from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any, Protocol

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, LazyFrame
from pavise.types import AwareDatetime, Int8, Int16, Int32, Int64, NaiveDatetime
from pavise.validators import Ge

VALIDATE: dict[str, Callable[[type, pl.DataFrame], object]] = {
    "DataFrame": lambda schema, df: DataFrame[schema](df),
    "LazyFrame": lambda schema, df: LazyFrame[schema](df.lazy()).collect(),
}
FRAMES = pytest.mark.parametrize("frame", list(VALIDATE))


def _frame(dtype: Any, values: list[Any] | None = None) -> pl.DataFrame:
    return pl.DataFrame({"a": pl.Series([1, 2] if values is None else values, dtype=dtype)})


def _schema(annotation: Any) -> type:
    bases: tuple[Any, ...] = (Protocol,)
    return type("S", bases, {"__annotations__": {"a": annotation}})


WIDTHS = [(Int8, pl.Int8), (Int16, pl.Int16), (Int32, pl.Int32), (Int64, pl.Int64)]


@FRAMES
@pytest.mark.parametrize("alias, dtype", WIDTHS)
def test_integer_width_accepts_its_dtype(frame: str, alias: Any, dtype: Any):
    VALIDATE[frame](_schema(alias), _frame(dtype))


@FRAMES
@pytest.mark.parametrize("dtype", [pl.Int32, pl.UInt64, pl.Int8])
def test_int64_rejects_integers_of_another_width_or_unsigned(frame: str, dtype: Any):
    with pytest.raises(
        ValidationError, match=rf"^Column 'a': expected int \(Bits\(64\)\), got {dtype}$"
    ) as e:
        VALIDATE[frame](_schema(Int64), _frame(dtype))

    assert e.value.check == "dtype"


@FRAMES
def test_width_is_checked_after_the_type(frame: str):
    with pytest.raises(ValidationError, match=r"^Column 'a': expected int, got Float64"):
        VALIDATE[frame](_schema(Int64), _frame(pl.Float64, [1.5, 2.5]))


@FRAMES
def test_optional_width_accepts_nulls(frame: str):
    VALIDATE[frame](_schema(Int32 | None), _frame(pl.Int32, [1, None]))


@FRAMES
def test_null_dtype_passes_an_optional_width_with_its_validators(frame: str):
    df = pl.DataFrame({"a": pl.Series([None, None], dtype=pl.Null)})

    VALIDATE[frame](_schema(Annotated[Int32 | None, Ge(0)]), df)


@FRAMES
def test_validators_apply_to_a_column_of_the_width(frame: str):
    with pytest.raises(ValidationError, match="^Column 'a': values must be >= 0"):
        VALIDATE[frame](_schema(Annotated[Int32, Ge(0)]), _frame(pl.Int32, [1, -1]))


NAIVE = [datetime(2024, 1, 1), datetime(2024, 1, 2)]


@FRAMES
@pytest.mark.parametrize("unit", ["ns", "us", "ms"])
def test_naive_datetime_accepts_a_naive_datetime_of_any_unit(frame: str, unit: Any):
    VALIDATE[frame](_schema(NaiveDatetime), _frame(pl.Datetime(unit), NAIVE))


@FRAMES
@pytest.mark.parametrize("time_zone", ["UTC", "Asia/Tokyo"])
def test_naive_datetime_rejects_a_time_zone(frame: str, time_zone: str):
    df = _frame(pl.Datetime("us"), NAIVE).with_columns(pl.col("a").dt.replace_time_zone(time_zone))

    message = (
        f"^Column 'a': expected datetime \\(Naive\\(\\)\\), got {re.escape(str(df['a'].dtype))}$"
    )
    with pytest.raises(ValidationError, match=message):
        VALIDATE[frame](_schema(NaiveDatetime), df)


@FRAMES
@pytest.mark.parametrize("time_zone", ["UTC", "Asia/Tokyo"])
def test_aware_datetime_accepts_any_time_zone(frame: str, time_zone: str):
    df = _frame(pl.Datetime("us"), NAIVE).with_columns(pl.col("a").dt.replace_time_zone(time_zone))

    VALIDATE[frame](_schema(AwareDatetime), df)


@FRAMES
def test_aware_datetime_rejects_a_naive_datetime(frame: str):
    message = r"^Column 'a': expected datetime \(Aware\(\)\), got Datetime"
    with pytest.raises(ValidationError, match=message):
        VALIDATE[frame](_schema(AwareDatetime), _frame(pl.Datetime("us"), NAIVE))


@FRAMES
def test_null_dtype_passes_an_optional_aware_datetime(frame: str):
    df = pl.DataFrame({"a": pl.Series([None], dtype=pl.Null)})

    VALIDATE[frame](_schema(AwareDatetime | None), df)


def test_lazyframe_rejects_the_width_before_collect():
    with pytest.raises(ValidationError, match=r"^Column 'a': expected int \(Bits\(64\)\)"):
        LazyFrame[_schema(Int64)](_frame(pl.Int32).lazy())


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Int8, pl.UInt16, pl.Float64, pl.Boolean])
def test_coerce_converts_numbers_to_the_width(dtype: Any):
    coerced = DataFrame[_schema(Int32)].coerce(_frame(pl.Int64, [1, 0]).cast({"a": dtype}))

    assert_frame_equal(coerced, _frame(pl.Int32, [1, 0]))


def test_coerce_reports_integers_beyond_the_width():
    with pytest.raises(
        ValidationError,
        match=r"^Column 'a': cannot coerce Int64 to int \(Bits\(8\)\) without losing values",
    ) as e:
        DataFrame[_schema(Int8)].coerce(_frame(pl.Int64, [1, 300]))

    assert e.value.check == "coerce"


def test_coerce_rebuilds_an_all_null_column_in_the_width():
    df = pl.DataFrame({"a": pl.Series([None, None], dtype=pl.Float64)})

    assert DataFrame[_schema(Int16 | None)].coerce(df).schema["a"] == pl.Int16


def test_coerce_does_not_add_or_drop_a_time_zone():
    naive = _frame(pl.Datetime("us"), NAIVE)
    aware = naive.with_columns(pl.col("a").dt.replace_time_zone("UTC"))

    with pytest.raises(ValidationError, match=r"expected datetime \(Naive\(\)\)"):
        DataFrame[_schema(NaiveDatetime)].coerce(aware)
    with pytest.raises(ValidationError, match=r"expected datetime \(Aware\(\)\)"):
        DataFrame[_schema(AwareDatetime)].coerce(naive)
    with pytest.raises(ValidationError, match=r"expected datetime, got Date"):
        DataFrame[_schema(AwareDatetime)].coerce(naive.with_columns(pl.col("a").cast(pl.Date)))


def test_coerce_converts_dates_to_a_naive_datetime():
    df = pl.DataFrame({"a": [datetime(2024, 1, 1).date()]})

    assert DataFrame[_schema(NaiveDatetime)].coerce(df).schema["a"] == pl.Datetime("us")


def test_coerce_rebuilds_an_all_null_column_in_a_time_zone():
    df = pl.DataFrame({"a": pl.Series([None], dtype=pl.Null)})

    coerced = DataFrame[_schema(AwareDatetime | None)].coerce(df)

    assert coerced.schema["a"] == pl.Datetime("us", "UTC")


class Marked(Protocol):
    a: Int32
    b: Int8 | None
    c: NaiveDatetime
    d: AwareDatetime


@FRAMES
def test_make_empty_builds_the_dtypes_of_the_markers(frame: str):
    df = DataFrame[Marked].make_empty()

    assert df.schema == pl.Schema(
        {"a": pl.Int32, "b": pl.Int8, "c": pl.Datetime("us"), "d": pl.Datetime("us", "UTC")}
    )
    VALIDATE[frame](Marked, df)
    assert LazyFrame[Marked].make_empty().collect_schema() == df.schema
