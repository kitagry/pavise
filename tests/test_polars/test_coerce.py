"""Tests for DataFrame[Schema].coerce and LazyFrame[Schema].coerce with polars."""

from datetime import date, datetime
from typing import Annotated, Literal, Protocol

import pytest

pytest.importorskip("polars")

import polars as pl
from polars.testing import assert_frame_equal

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, LazyFrame
from pavise.validators import Range


class Ints(Protocol):
    a: int


class OptionalInts(Protocol):
    a: int | None


class Floats(Protocol):
    a: float


class Bools(Protocol):
    a: bool


class Strs(Protocol):
    a: str


class Datetimes(Protocol):
    a: datetime


class Dates(Protocol):
    a: date


def test_coerce_converts_integral_floats_to_int() -> None:
    coerced = DataFrame[Ints].coerce(pl.DataFrame({"a": [1.0, 2.0]}))

    assert type(coerced) is DataFrame[Ints]
    assert_frame_equal(pl.DataFrame(coerced), pl.DataFrame({"a": [1, 2]}))


def test_coerce_rejects_floats_with_a_fraction_with_the_rows() -> None:
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Ints].coerce(pl.DataFrame({"a": [1.0, 1.5, 2.0, 2.25]}))

    assert str(exc_info.value) == (
        "Column 'a': cannot coerce Float64 to int without losing values\n\n"
        "Sample invalid values (showing first 2 of 2):\n"
        "  Row 1: 1.5\n"
        "  Row 3: 2.25"
    )


def test_coerce_keeps_nulls_of_an_optional_int() -> None:
    coerced = DataFrame[OptionalInts].coerce(pl.DataFrame({"a": [1.0, None]}))

    assert_frame_equal(pl.DataFrame(coerced), pl.DataFrame({"a": [1, None]}))


def test_coerce_gives_an_all_null_column_the_declared_dtype() -> None:
    coerced = DataFrame[OptionalInts].coerce(pl.DataFrame({"a": [None, None]}))

    assert_frame_equal(
        pl.DataFrame(coerced), pl.DataFrame({"a": [None, None]}, schema={"a": pl.Int64})
    )


def test_coerce_leaves_nulls_of_a_non_optional_column_to_validation() -> None:
    with pytest.raises(ValidationError, match="is non-optional but contains null values"):
        DataFrame[Ints].coerce(pl.DataFrame({"a": [1.0, None]}))


def test_coerce_rejects_ints_that_float_cannot_hold_exactly() -> None:
    with pytest.raises(ValidationError, match="cannot coerce Int64 to float without losing"):
        DataFrame[Floats].coerce(pl.DataFrame({"a": [2**53 + 1]}))


def test_coerce_rejects_nan_for_int() -> None:
    with pytest.raises(ValidationError, match="Row 0: nan"):
        DataFrame[Ints].coerce(pl.DataFrame({"a": [float("nan")]}))


def test_coerce_rejects_negative_values_for_an_unsigned_dtype() -> None:
    class Unsigned(Protocol):
        a: pl.UInt64

    with pytest.raises(ValidationError, match="Row 0: -1"):
        DataFrame[Unsigned].coerce(pl.DataFrame({"a": [-1]}))


@pytest.mark.parametrize(
    ("schema", "values", "expected"),
    [
        pytest.param(Floats, [1, 2], pl.Series("a", [1.0, 2.0]), id="int to float"),
        pytest.param(Bools, [0, 1], pl.Series("a", [False, True]), id="int to bool"),
        pytest.param(Ints, [False, True], pl.Series("a", [0, 1]), id="bool to int"),
        pytest.param(
            Datetimes,
            [date(2024, 1, 1)],
            pl.Series("a", [datetime(2024, 1, 1)], dtype=pl.Datetime("us")),
            id="date to datetime",
        ),
        pytest.param(
            Dates, [datetime(2024, 1, 1)], pl.Series("a", [date(2024, 1, 1)]), id="datetime to date"
        ),
    ],
)
def test_coerce_converts_between_types_keeping_the_values(
    schema: type, values: list[object], expected: pl.Series
) -> None:
    coerced = DataFrame[schema].coerce(pl.DataFrame({"a": values}))

    assert_frame_equal(pl.DataFrame(coerced), expected.to_frame())


@pytest.mark.parametrize(
    ("schema", "values", "message"),
    [
        pytest.param(Bools, [0, 2], "cannot coerce Int64 to bool", id="2 to bool"),
        pytest.param(
            Dates, [datetime(2024, 1, 1, 9)], "cannot coerce Datetime", id="datetime with a time"
        ),
    ],
)
def test_coerce_rejects_conversions_that_change_values(
    schema: type, values: list[object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        DataFrame[schema].coerce(pl.DataFrame({"a": values}))


def test_coerce_converts_categoricals_to_str() -> None:
    coerced = DataFrame[Strs].coerce(
        pl.DataFrame({"a": pl.Series(["x", "y"], dtype=pl.Categorical)})
    )

    assert_frame_equal(pl.DataFrame(coerced), pl.DataFrame({"a": ["x", "y"]}))


def test_coerce_does_not_parse_strings() -> None:
    with pytest.raises(ValidationError, match="expected int, got String"):
        DataFrame[Ints].coerce(pl.DataFrame({"a": ["1"]}))


def test_coerce_converts_the_values_of_a_literal() -> None:
    class Levels(Protocol):
        a: Literal[1, 2]

    coerced = DataFrame[Levels].coerce(pl.DataFrame({"a": [1.0, 2.0]}))

    assert_frame_equal(pl.DataFrame(coerced), pl.DataFrame({"a": [1, 2]}))


def test_coerce_converts_to_an_annotated_dtype() -> None:
    class Int32s(Protocol):
        a: pl.Int32

    coerced = DataFrame[Int32s].coerce(pl.DataFrame({"a": [1.0]}))

    assert_frame_equal(pl.DataFrame(coerced), pl.DataFrame({"a": [1]}, schema={"a": pl.Int32}))


def test_coerce_converts_a_time_zone_to_the_annotated_one() -> None:
    class Utc(Protocol):
        a: pl.Datetime("us", "UTC")  # type: ignore[valid-type]

    tokyo = pl.Series("a", [datetime(2024, 1, 1, 9)]).dt.replace_time_zone("Asia/Tokyo")

    coerced = DataFrame[Utc].coerce(tokyo.to_frame())

    expected = pl.Series("a", [datetime(2024, 1, 1)]).dt.replace_time_zone("UTC")
    assert_frame_equal(pl.DataFrame(coerced), expected.to_frame())


def test_coerce_does_not_assume_a_time_zone_for_naive_datetimes() -> None:
    class Utc(Protocol):
        a: pl.Datetime("us", "UTC")  # type: ignore[valid-type]

    with pytest.raises(ValidationError, match="expected Datetime"):
        DataFrame[Utc].coerce(pl.DataFrame({"a": [datetime(2024, 1, 1)]}))


def test_coerce_does_not_assume_a_time_zone_for_dates() -> None:
    class Utc(Protocol):
        a: pl.Datetime("us", "UTC")  # type: ignore[valid-type]

    with pytest.raises(ValidationError, match="expected Datetime"):
        DataFrame[Utc].coerce(pl.DataFrame({"a": [date(2024, 1, 1)]}))


def test_coerce_does_not_convert_datetimes_with_a_time_zone_to_dates() -> None:
    # Casting takes the date in UTC, so 09:00 in Tokyo would pass as midnight
    tokyo = pl.Series("a", [datetime(2024, 1, 1, 9)]).dt.replace_time_zone("Asia/Tokyo")

    with pytest.raises(ValidationError, match="expected date"):
        DataFrame[Dates].coerce(tokyo.to_frame())


def test_coerce_leaves_columns_of_the_declared_type_as_they_are() -> None:
    coerced = DataFrame[Ints].coerce(pl.DataFrame({"a": [1]}, schema={"a": pl.Int32}))

    assert coerced.schema["a"] == pl.Int32


def test_coerce_leaves_union_columns_to_validation() -> None:
    class IntOrStr(Protocol):
        a: int | str

    with pytest.raises(ValidationError, match="expected int \\| str"):
        DataFrame[IntOrStr].coerce(pl.DataFrame({"a": [1.5]}))


def test_coerce_validates_the_converted_values() -> None:
    class Small(Protocol):
        a: Annotated[int, Range(0, 1)]

    with pytest.raises(ValidationError, match="Row 0: 5"):
        DataFrame[Small].coerce(pl.DataFrame({"a": [5.0]}))


def test_coerce_rejects_extra_columns_in_strict_mode() -> None:
    with pytest.raises(ValidationError, match="Strict mode"):
        DataFrame[Ints].coerce(pl.DataFrame({"a": [1.0], "b": [1]}), strict=True)


def test_lazyframe_coerce_converts_the_schema_before_collecting() -> None:
    coerced = LazyFrame[Ints].coerce(pl.LazyFrame({"a": [1.0, 2.0]}))

    assert type(coerced) is LazyFrame[Ints]
    assert coerced.collect_schema() == pl.Schema({"a": pl.Int64})


def test_lazyframe_coerce_converts_the_values_when_collected() -> None:
    collected = LazyFrame[Ints].coerce(pl.LazyFrame({"a": [1.0, 2.0]})).collect()

    assert type(collected) is DataFrame[Ints]
    assert_frame_equal(pl.DataFrame(collected), pl.DataFrame({"a": [1, 2]}))


def test_lazyframe_coerce_rejects_lost_values_when_collected() -> None:
    coerced = LazyFrame[Ints].coerce(pl.LazyFrame({"a": [1.0, 1.5]}))

    with pytest.raises(ValidationError, match="cannot coerce Float64 to int"):
        coerced.collect()


def test_lazyframe_coerce_rejects_lost_values_after_further_operations() -> None:
    plain = LazyFrame[Ints].coerce(pl.LazyFrame({"a": [1.0, 1.5]})).filter(pl.col("a") > 0)

    with pytest.raises(ValidationError, match="cannot coerce Float64 to int"):
        plain.collect()
