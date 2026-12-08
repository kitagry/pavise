import math
from collections.abc import Callable
from dataclasses import make_dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from typing import Annotated, Any, Literal, Protocol

import numpy as np
import polars as pl
import pytest

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, LazyFrame
from pavise.validators import Custom, Ge, Gt, In, Le, Lt, MaxLen, MinLen, Range, Regex, Unique


class AgeSchema(Protocol):
    age: Annotated[int, Range(0, 150)]


class UserIdSchema(Protocol):
    user_id: Annotated[int, Unique()]


class StatusSchema(Protocol):
    status: Annotated[str, In(["pending", "approved", "rejected"])]


class EmailSchema(Protocol):
    email: Annotated[str, Regex(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")]


class UsernameMinLenSchema(Protocol):
    username: Annotated[str, MinLen(3)]


class UsernameMaxLenSchema(Protocol):
    username: Annotated[str, MaxLen(20)]


def test_range_validator_accepts_values_within_range():
    """Range validator accepts values within the specified range"""
    df = pl.DataFrame({"age": [25, 30, 45, 100]})
    result = DataFrame[AgeSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_range_validator_rejects_values_below_minimum():
    """Range validator rejects values below the minimum"""
    df = pl.DataFrame({"age": [25, -5, 30]})
    with pytest.raises(ValidationError, match="age.*range"):
        DataFrame[AgeSchema](df)


def test_range_validator_rejects_values_above_maximum():
    """Range validator rejects values above the maximum"""
    df = pl.DataFrame({"age": [25, 200, 30]})
    with pytest.raises(ValidationError, match="age.*range"):
        DataFrame[AgeSchema](df)


def test_unique_validator_accepts_unique_values():
    """Unique validator accepts columns with all unique values"""
    df = pl.DataFrame({"user_id": [1, 2, 3, 4]})
    result = DataFrame[UserIdSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_unique_validator_rejects_duplicate_values():
    """Unique validator rejects columns with duplicate values"""
    df = pl.DataFrame({"user_id": [1, 2, 2, 3]})
    with pytest.raises(ValidationError, match="user_id.*duplicate"):
        DataFrame[UserIdSchema](df)


def test_in_validator_accepts_allowed_values():
    """In validator accepts values within the allowed set"""
    df = pl.DataFrame({"status": ["pending", "approved", "rejected", "pending"]})
    result = DataFrame[StatusSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_in_validator_rejects_disallowed_values():
    """In validator rejects values not in the allowed set"""
    df = pl.DataFrame({"status": ["pending", "invalid", "approved"]})
    with pytest.raises(ValidationError, match="status.*allowed values"):
        DataFrame[StatusSchema](df)


class UnionInSchema(Protocol):
    v: Annotated[int | str | None, In([1, "a"])]


class UnionInSameTypeSchema(Protocol):
    v: Annotated[int | str, In([1, 2])]


class MixedInSchema(Protocol):
    v: Annotated[int, In([1, "a"])]


def test_in_validator_accepts_allowed_union_values():
    """A union column is stored as Object, which polars' is_in cannot check"""
    df = pl.DataFrame({"v": pl.Series([1, "a", None, 1], dtype=pl.Object)})
    result = DataFrame[UnionInSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_in_validator_rejects_disallowed_union_values():
    df = pl.DataFrame({"v": pl.Series([1, "a", "b", 3], dtype=pl.Object)})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[UnionInSchema](df)
    assert str(exc_info.value) == (
        "Column 'v': contains values not in allowed values\n\n"
        "Sample invalid values (showing first 2 of 2):\n"
        "  Row 2: 'b'\n"
        "  Row 3: 3"
    )


def test_in_validator_rejects_union_values_of_another_type_than_allowed():
    df = pl.DataFrame({"v": pl.Series([1, "a", 2], dtype=pl.Object)})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[UnionInSameTypeSchema](df)
    assert exc_info.value.invalid_samples == [(1, "a")]


def test_in_validator_rejects_disallowed_union_values_on_lazyframe_collect():
    lf = pl.LazyFrame({"v": pl.Series([1, "b"], dtype=pl.Object)})
    with pytest.raises(ValidationError) as exc_info:
        LazyFrame[UnionInSchema](lf).collect()
    assert exc_info.value.invalid_samples == [(1, "b")]


def test_in_validator_with_mixed_allowed_values_checks_plain_column():
    """Allowed values of several types cannot form one polars Series"""
    assert isinstance(DataFrame[MixedInSchema](pl.DataFrame({"v": [1, 1]})), pl.DataFrame)
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[MixedInSchema](pl.DataFrame({"v": [1, 2]}))
    assert exc_info.value.invalid_samples == [(1, 2)]


_DAY = date(2024, 1, 1)


def np_datetime64(value: str) -> Callable[[], Any]:
    """A numpy datetime64, made in the test so that only that case skips without numpy"""

    def make() -> Any:
        np = pytest.importorskip("numpy")
        return np.datetime64(value)

    return make


def _resolve(value: Any) -> Any:
    return value() if callable(value) else value


def _validate(frame_type: str, schema: type, df: pl.DataFrame) -> None:
    if frame_type == "DataFrame":
        DataFrame[schema](df)
    else:
        LazyFrame[schema](df.lazy()).collect()


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param([_DAY], id="date"),
        pytest.param([datetime(2024, 1, 1)], id="datetime"),
        pytest.param([np_datetime64("2024-01-01")], id="datetime64"),
        pytest.param([None, datetime(2024, 1, 1)], id="none-and-datetime"),
        pytest.param([datetime(2024, 1, 1), "2024-01-02"], id="datetime-and-str"),
    ],
)
def test_in_validator_matches_a_midnight_datetime_on_a_date_column(
    frame_type: str, allowed: list[Any]
) -> None:
    """A naive datetime at midnight is the date of that day on a Date column, as with pandas"""

    allowed = [_resolve(value) for value in allowed]

    class Schema(Protocol):
        v: Annotated[date | None, In(allowed)]

    _validate(frame_type, Schema, pl.DataFrame({"v": [_DAY, None]}, schema={"v": pl.Date}))


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param(datetime(2024, 1, 1, 12), id="noon"),
        pytest.param(datetime(2024, 1, 1, 0, 0, 0, 1), id="past-midnight"),
        pytest.param(np_datetime64("2024-01-01T12:00"), id="datetime64-noon"),
        pytest.param(datetime(2024, 1, 1, tzinfo=UTC), id="aware-midnight"),
        pytest.param("2024-01-01", id="str"),
        pytest.param(19723, id="int"),
    ],
)
def test_in_validator_never_matches_other_values_on_a_date_column(
    frame_type: str, allowed: Any
) -> None:
    allowed = _resolve(allowed)

    class Schema(Protocol):
        v: Annotated[date, In([allowed])]

    with pytest.raises(ValidationError, match="v.*allowed values"):
        _validate(frame_type, Schema, pl.DataFrame({"v": [_DAY]}))


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param([_DAY], id="date"),
        # several types cannot form one polars Series, so the values are compared in Python
        pytest.param([_DAY, "2024-01-01"], id="date-and-str"),
        # out of the nanosecond range, so it must not stop the other values from matching
        pytest.param([date(1, 1, 1), _DAY], id="out-of-bounds-date"),
        pytest.param([None, datetime(2024, 1, 1)], id="none-and-datetime"),
    ],
)
def test_in_validator_matches_a_date_with_midnight_on_a_datetime_column(
    frame_type: str, unit: Literal["ms", "us", "ns"], allowed: list[Any]
) -> None:
    """A date in In is midnight of that day on a Datetime column, as a date bound is"""

    class Schema(Protocol):
        v: Annotated[datetime | None, In(allowed)]

    df = pl.DataFrame({"v": pl.Series([datetime(2024, 1, 1), None], dtype=pl.Datetime(unit))})
    _validate(frame_type, Schema, df)


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize(
    "make_allowed",
    [
        pytest.param(lambda pd, np: [pd.Timestamp(2024, 1, 1)], id="Timestamp"),
        pytest.param(lambda pd, np: [np.datetime64("2024-01-01")], id="datetime64-day"),
        pytest.param(
            lambda pd, np: [np.datetime64("2024-01-01T00:00:00.000000000")], id="datetime64-ns"
        ),
        pytest.param(
            lambda pd, np: [np.datetime64("NaT", "ns"), np.datetime64("2024-01")],
            id="datetime64-month",
        ),
        # NaT names no instant, so it must not stop the other values from matching
        pytest.param(lambda pd, np: [pd.NaT, pd.Timestamp(2024, 1, 1)], id="NaT"),
    ],
)
def test_in_validator_matches_pandas_and_numpy_datetimes_on_a_datetime_column(
    frame_type: str, unit: Literal["ms", "us", "ns"], make_allowed: Callable[[Any, Any], list[Any]]
) -> None:
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")
    allowed = make_allowed(pd, np)

    class Schema(Protocol):
        v: Annotated[datetime, In(allowed)]

    df = pl.DataFrame({"v": pl.Series([datetime(2024, 1, 1)], dtype=pl.Datetime(unit))})
    _validate(frame_type, Schema, df)


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
def test_in_validator_matches_a_numpy_week_on_a_datetime_column(frame_type: str) -> None:
    """numpy counts weeks from the epoch, a Thursday, as pandas reads them"""
    np = pytest.importorskip("numpy")

    class Schema(Protocol):
        v: Annotated[datetime, In([np.datetime64("2023-12-28", "W")])]

    df = pl.DataFrame({"v": [datetime(2023, 12, 28)]})
    _validate(frame_type, Schema, df)


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
@pytest.mark.parametrize(
    "make_allowed",
    [
        pytest.param(lambda np: [np.timedelta64(1, "D")], id="days"),
        pytest.param(lambda np: [np.timedelta64(86_400, "s")], id="seconds"),
        pytest.param(lambda np: [np.timedelta64(86_400_000_000, "us")], id="microseconds"),
        pytest.param(lambda np: [np.timedelta64(86_400_000_000_000, "ns")], id="nanoseconds"),
        # With another value, so that typing's cache of Annotated does not compare this In with
        # the one of a day, which numpy cannot do between days and picoseconds
        pytest.param(
            lambda np: [np.timedelta64(86_400 * 10**12, "ps"), timedelta(days=3)],
            id="picoseconds",
        ),
        pytest.param(lambda np: [np.timedelta64(1, "D"), timedelta(days=2)], id="with-timedelta"),
        # NaT and month-long durations equal no duration, so they must not stop the other
        # values from matching
        pytest.param(
            lambda np: [
                np.timedelta64("NaT", "us"),
                np.timedelta64(1, "M"),
                np.timedelta64(1, "D"),
            ],
            id="NaT-and-months",
        ),
    ],
)
def test_in_validator_matches_numpy_timedeltas_of_equal_length_on_a_duration_column(
    frame_type: str, unit: Literal["ms", "us", "ns"], make_allowed: Callable[[Any], list[Any]]
) -> None:
    """A timedelta64 in In matches the durations of equal length, whatever its unit, as with
    pandas: https://github.com/kitagry/pavise/issues/184"""
    np = pytest.importorskip("numpy")
    allowed = make_allowed(np)

    class Schema(Protocol):
        v: Annotated[timedelta | None, In(allowed)]

    df = pl.DataFrame({"v": pl.Series([timedelta(days=1), None], dtype=pl.Duration(unit))})
    _validate(frame_type, Schema, df)


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
@pytest.mark.parametrize(
    "make_allowed",
    [
        pytest.param(lambda np: np.timedelta64(1, "M"), id="month"),
        pytest.param(lambda np: np.timedelta64(1, "Y"), id="year"),
        pytest.param(lambda np: np.timedelta64("NaT", "us"), id="NaT"),
        pytest.param(lambda np: np.timedelta64(86_400_000_000_001, "ns"), id="finer"),
        pytest.param(lambda np: np.timedelta64(86_400 * 10**12 + 1, "ps"), id="finer-than-ns"),
        pytest.param(lambda np: np.timedelta64(2, "D"), id="other-length"),
    ],
)
def test_in_validator_never_matches_other_numpy_timedeltas_on_a_duration_column(
    frame_type: str, make_allowed: Callable[[Any], Any]
) -> None:
    np = pytest.importorskip("numpy")
    allowed = make_allowed(np)

    class Schema(Protocol):
        v: Annotated[timedelta, In([allowed])]

    with pytest.raises(ValidationError, match="v.*allowed values"):
        _validate(frame_type, Schema, pl.DataFrame({"v": pl.Series([timedelta(days=1)])}))


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
def test_in_validator_never_matches_a_timestamp_finer_than_the_column_unit(
    frame_type: str,
) -> None:
    pd = pytest.importorskip("pandas")

    class Schema(Protocol):
        v: Annotated[datetime, In([pd.Timestamp(2024, 1, 1, nanosecond=1)])]

    df = pl.DataFrame({"v": pl.Series([datetime(2024, 1, 1)], dtype=pl.Datetime("us"))})
    with pytest.raises(ValidationError, match="v.*allowed values"):
        _validate(frame_type, Schema, df)


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
def test_in_validator_rejects_other_times_of_an_allowed_date(frame_type: str) -> None:
    class Schema(Protocol):
        v: Annotated[datetime, In([_DAY])]

    df = pl.DataFrame({"v": [datetime(2024, 1, 1), datetime(2024, 1, 1, 12)]})
    with pytest.raises(ValidationError) as exc_info:
        _validate(frame_type, Schema, df)
    assert exc_info.value.invalid_samples == [(1, datetime(2024, 1, 1, 12))]


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
def test_in_validator_never_matches_a_date_on_a_tz_aware_column(frame_type: str) -> None:
    """A date names no instant, so it matches no value of a tz-aware column"""

    class Schema(Protocol):
        v: Annotated[datetime, In([_DAY])]

    df = pl.DataFrame({"v": pl.Series([datetime(2024, 1, 1)], dtype=pl.Datetime("us", "UTC"))})
    with pytest.raises(ValidationError, match="v.*allowed values"):
        _validate(frame_type, Schema, df)


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
def test_in_validator_matches_aware_values_on_a_tz_aware_column(frame_type: str) -> None:
    class Schema(Protocol):
        v: Annotated[datetime, In([datetime(2024, 1, 1, 9, tzinfo=timezone(timedelta(hours=9)))])]

    df = pl.DataFrame({"v": pl.Series([datetime(2024, 1, 1)], dtype=pl.Datetime("ns", "UTC"))})
    _validate(frame_type, Schema, df)


@pytest.mark.parametrize("frame_type", ["DataFrame", "LazyFrame"])
def test_in_validator_never_matches_a_value_finer_than_the_column_unit(frame_type: str) -> None:
    class Schema(Protocol):
        v: Annotated[datetime, In([datetime(2024, 1, 1, 0, 0, 0, 500)])]

    df = pl.DataFrame({"v": pl.Series([datetime(2024, 1, 1)], dtype=pl.Datetime("ms"))})
    with pytest.raises(ValidationError, match="v.*allowed values"):
        _validate(frame_type, Schema, df)


class StrInIntSchema(Protocol):
    v: Annotated[str, In([1, 2])]


def test_in_validator_with_allowed_values_of_another_dtype_rejects_all_values():
    """polars' is_in refuses allowed values of another dtype than the column"""
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[StrInIntSchema](pl.DataFrame({"v": ["a", "b"]}))
    assert exc_info.value.invalid_samples == [(0, "a"), (1, "b")]


class AnyInSchema(Protocol):
    v: Annotated[Any, In([1, "a"])]


def test_in_validator_on_object_column_compares_unhashable_values():
    df = pl.DataFrame({"v": pl.Series([[1], 1, "a"], dtype=pl.Object)})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyInSchema](df)
    assert str(exc_info.value) == (
        "Column 'v': contains values not in allowed values\n\n"
        "Sample invalid values (showing first 1 of 1):\n"
        "  Row 0: [1]"
    )


@pytest.mark.parametrize(
    ("annotation", "values"),
    [
        pytest.param(Annotated[str | None, In(["a", "b"])], ["a", None, "b"], id="str-none"),
        pytest.param(Annotated[float | None, In([1.0, 2.0])], [1.0, None], id="float-null"),
        pytest.param(Annotated[int | None, In([1, 2])], [1, None, 2], id="int-null"),
    ],
)
def test_in_validator_ignores_null_in_optional_column(annotation: Any, values: list[Any]) -> None:
    """In validator skips nulls in Optional columns like the comparison validators do"""
    schema = type("Schema", (), {"__annotations__": {"v": annotation}})
    df = pl.DataFrame({"v": values})
    DataFrame[schema](df)


def test_in_validator_still_rejects_null_in_non_optional_column() -> None:
    """Nulls in a non-Optional column are rejected by the null check, not by In"""

    class Schema(Protocol):
        v: Annotated[str, In(["a"])]

    with pytest.raises(ValidationError, match="v.*non-optional but contains null"):
        DataFrame[Schema](pl.DataFrame({"v": ["a", None]}))


def test_regex_validator_accepts_matching_values():
    """Regex validator accepts values that match the pattern"""
    df = pl.DataFrame({"email": ["user@example.com", "test@test.org", "admin@company.co.jp"]})
    result = DataFrame[EmailSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_regex_validator_rejects_non_matching_values():
    """Regex validator rejects values that don't match the pattern"""
    df = pl.DataFrame({"email": ["user@example.com", "invalid-email", "test@test.org"]})
    with pytest.raises(ValidationError, match="email.*pattern"):
        DataFrame[EmailSchema](df)


@pytest.mark.parametrize(
    ("pattern", "value"),
    [
        (r"[a-z]+", "abc123"),
        (r"[a-z]+", "123abc"),
        (r"a|b", "ab"),
    ],
)
def test_regex_validator_rejects_partial_match(pattern: str, value: str):
    """Regex validator requires the whole string to match the pattern"""

    class Schema(Protocol):
        v: Annotated[str, Regex(pattern)]

    df = pl.DataFrame({"v": [value]})
    with pytest.raises(ValidationError, match="v.*pattern"):
        DataFrame[Schema](df)


@pytest.mark.parametrize(
    ("pattern", "value"),
    [
        (r"[a-z]+", "abc"),
        (r"a|b", "b"),
        (r"^[a-z]+$", "abc"),
    ],
)
def test_regex_validator_accepts_full_match(pattern: str, value: str):
    """Regex validator accepts values whose whole string matches the pattern"""

    class Schema(Protocol):
        v: Annotated[str, Regex(pattern)]

    df = pl.DataFrame({"v": [value]})
    DataFrame[Schema](df)


def test_regex_validator_ignores_null_in_optional_column():
    """Regex validator skips nulls in Optional columns like the comparison validators do"""

    class Schema(Protocol):
        v: Annotated[str | None, Regex(r"[a-z]+")]

    df = pl.DataFrame({"v": ["abc", None]})
    DataFrame[Schema](df)


def test_minlen_validator_accepts_valid_length():
    """MinLen validator accepts strings with sufficient length"""
    df = pl.DataFrame({"username": ["alice", "bob123", "charlie"]})
    result = DataFrame[UsernameMinLenSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_minlen_validator_rejects_short_strings():
    """MinLen validator rejects strings that are too short"""
    df = pl.DataFrame({"username": ["alice", "ab", "charlie"]})
    with pytest.raises(ValidationError, match="username.*length"):
        DataFrame[UsernameMinLenSchema](df)


def test_maxlen_validator_accepts_valid_length():
    """MaxLen validator accepts strings within length limit"""
    df = pl.DataFrame({"username": ["alice", "bob", "verylongusername123"]})
    result = DataFrame[UsernameMaxLenSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_maxlen_validator_rejects_long_strings():
    """MaxLen validator rejects strings that are too long"""
    df = pl.DataFrame({"username": ["alice", "thisusernameiswaytoolongtobevalid", "bob"]})
    with pytest.raises(ValidationError, match="username.*length"):
        DataFrame[UsernameMaxLenSchema](df)


def is_positive(value: Any) -> bool:
    """Custom validator function for testing."""
    return value > 0


class CustomValidatorSchema(Protocol):
    value: Annotated[int, Custom(is_positive, "must be positive")]


def test_custom_validator_accepts_valid_values():
    """Custom validator accepts values that pass the validation function"""
    df = pl.DataFrame({"value": [1, 2, 3, 100]})
    result = DataFrame[CustomValidatorSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_custom_validator_rejects_invalid_values():
    """Custom validator rejects values that fail the validation function"""
    df = pl.DataFrame({"value": [1, -5, 3]})
    with pytest.raises(ValidationError, match="value.*must be positive"):
        DataFrame[CustomValidatorSchema](df)


class Recorder:
    """A Custom function that records the values it is given and accepts all but -1."""

    def __init__(self) -> None:
        self.seen: list[Any] = []

    def __call__(self, value: Any) -> bool:
        self.seen.append(value)
        return value != -1


@pytest.mark.parametrize(
    "kind, series",
    [
        (int, pl.Series([1, None, 3], dtype=pl.Int64)),
        (float, pl.Series([1.5, None, 3.5], dtype=pl.Float64)),
        (str, pl.Series(["a", None, "c"], dtype=pl.String)),
        (datetime, pl.Series([datetime(2024, 1, 1), None], dtype=pl.Datetime)),
    ],
)
def test_custom_is_not_called_on_nulls_in_an_optional_column(kind: type, series: pl.Series):
    recorder = Recorder()

    class Schema(Protocol):
        x: Annotated[kind | None, Custom(recorder, "rejected")]  # type: ignore[valid-type]

    DataFrame[Schema](pl.DataFrame({"x": series}))

    assert recorder.seen == series.drop_nulls().to_list()


def test_custom_rejects_a_value_next_to_nulls_and_reports_its_row():
    def is_positive_str(value: Any) -> bool:
        return value.startswith("+")

    class Schema(Protocol):
        s: Annotated[str | None, Custom(is_positive_str, "must start with +")]

    df = pl.DataFrame({"s": ["+1", None, "-2", None]})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema](df)
    assert str(exc_info.value) == (
        "Column 's': must start with +\n\n"
        "Sample invalid values (showing first 1 of 1):\n  Row 2: '-2'"
    )


@pytest.mark.parametrize(
    "series",
    [
        pl.Series([], dtype=pl.Int64),
        pl.Series([None, None], dtype=pl.Int64),
        pl.Series([None, None], dtype=pl.Null),
    ],
)
def test_custom_passes_an_empty_or_all_null_optional_column(series: pl.Series):
    def never(value: Any) -> bool:
        return False

    class Schema(Protocol):
        x: Annotated[int | None, Custom(never, "never valid")]

    DataFrame[Schema](pl.DataFrame({"x": series}))


def test_custom_on_an_empty_or_all_null_lazyframe_column_passes():
    def never(value: Any) -> bool:
        return False

    class Schema(Protocol):
        x: Annotated[int | None, Custom(never, "never valid")]

    LazyFrame[Schema](pl.LazyFrame({"x": pl.Series([None, None], dtype=pl.Int64)})).collect()


@pytest.mark.parametrize("values", [[2**53 + 1], [2**53 + 1, None], [None, 2**53 + 1]])
def test_custom_gets_python_ints_from_an_int64_column_with_or_without_nulls(
    values: list[Any],
):
    recorder = Recorder()

    class Schema(Protocol):
        x: Annotated[int | None, Custom(recorder, "rejected")]

    DataFrame[Schema](pl.DataFrame({"x": pl.Series(values, dtype=pl.Int64)}))

    assert recorder.seen == [2**53 + 1]
    assert [type(v) for v in recorder.seen] == [int]


@pytest.mark.parametrize(
    "func",
    [
        pytest.param(lambda v: None, id="None"),
        pytest.param(lambda v: v - v, id="falsy int"),
    ],
)
def test_custom_treats_a_falsy_result_as_a_rejection(func: Any):
    class Schema(Protocol):
        x: Annotated[int | None, Custom(func, "rejected")]

    with pytest.raises(ValidationError, match="rejected"):
        DataFrame[Schema](pl.DataFrame({"x": pl.Series([1, None], dtype=pl.Int64)}))


def test_custom_accepts_a_truthy_result_that_is_not_a_bool():
    class Schema(Protocol):
        x: Annotated[int | None, Custom(lambda v: v, "rejected")]

    DataFrame[Schema](pl.DataFrame({"x": pl.Series([1, None, 2], dtype=pl.Int64)}))


class GeSchema(Protocol):
    score: Annotated[int, Ge(0)]


class GtSchema(Protocol):
    score: Annotated[int, Gt(0)]


class LeSchema(Protocol):
    score: Annotated[int, Le(100)]


class LtSchema(Protocol):
    score: Annotated[int, Lt(100)]


class OptionalGeSchema(Protocol):
    score: Annotated[float | None, Ge(0)]


@pytest.mark.parametrize(
    "schema, values",
    [
        (GeSchema, [0, 1, 1000]),
        (GtSchema, [1, 1000]),
        (LeSchema, [-1000, 99, 100]),
        (LtSchema, [-1000, 99]),
    ],
)
def test_comparison_validator_accepts_values_satisfying_bound(
    schema: type[Any], values: list[int]
) -> None:
    """Comparison validators accept values that satisfy the bound, including inclusive edges"""
    df = pl.DataFrame({"score": values})
    result = DataFrame[schema](df)
    assert isinstance(result, pl.DataFrame)


@pytest.mark.parametrize(
    "schema, values, expected_message",
    [
        (GeSchema, [5, -1], "score.*>= 0"),
        (GtSchema, [5, 0], "score.*> 0"),
        (LeSchema, [5, 101], "score.*<= 100"),
        (LtSchema, [5, 100], "score.*< 100"),
    ],
)
def test_comparison_validator_rejects_values_violating_bound(
    schema: type[Any], values: list[int], expected_message: str
) -> None:
    """Comparison validators reject values that violate the bound, including exclusive edges"""
    df = pl.DataFrame({"score": values})
    with pytest.raises(ValidationError, match=expected_message):
        DataFrame[schema](df)


def test_comparison_validator_ignores_null_in_optional_column():
    """Comparison validators skip nulls in Optional columns like Range does"""
    df = pl.DataFrame({"score": [1.5, None, 0.0]})
    result = DataFrame[OptionalGeSchema](df)
    assert isinstance(result, pl.DataFrame)


class OptionalOutsideAnnotatedSchema(Protocol):
    score: Annotated[int, Range(0, 10)] | None


def test_validator_applies_when_optional_wraps_annotated():
    """Annotated[T, ...] | None means the same as Annotated[T | None, ...]"""
    df = pl.DataFrame({"score": [1, None, 20]})
    with pytest.raises(ValidationError, match="score.*range"):
        DataFrame[OptionalOutsideAnnotatedSchema](df)


def test_optional_wrapping_annotated_accepts_nulls():
    """The None outside Annotated makes the column nullable"""
    df = pl.DataFrame({"score": [1, None, 10]})
    result = DataFrame[OptionalOutsideAnnotatedSchema](df)
    assert isinstance(result, pl.DataFrame)


class FloatGeSchema(Protocol):
    score: Annotated[float, Ge(0)]


class FloatLeSchema(Protocol):
    score: Annotated[float, Le(100)]


@pytest.mark.parametrize("schema", [FloatGeSchema, FloatLeSchema])
def test_comparison_validator_rejects_nan(schema: type[Any]) -> None:
    """NaN satisfies no bound, even though polars orders NaN above every number"""
    df = pl.DataFrame({"score": [1.0, float("nan")]})
    with pytest.raises(ValidationError, match="score"):
        DataFrame[schema](df)


class StrictGe(Ge):
    pass


class SubclassGeSchema(Protocol):
    score: Annotated[int, StrictGe(0)]


def test_comparison_validator_subclass_is_applied():
    """Subclasses of comparison validators are dispatched like the base class"""
    df = pl.DataFrame({"score": [1, -1]})
    with pytest.raises(ValidationError, match="score.*>= 0"):
        DataFrame[SubclassGeSchema](df)


@pytest.mark.parametrize(
    "validator, expected_name",
    [
        (Range(0, 10), "Range"),
        (Ge(0), "Ge"),
        (Gt(0), "Gt"),
        (Le(0), "Le"),
        (Lt(0), "Lt"),
    ],
)
def test_numeric_validator_rejects_string_column(validator: Any, expected_name: str) -> None:
    """Numeric validators raise ValidationError on a non-numeric column instead of comparing"""

    class Schema(Protocol):
        v: Annotated[str, validator]

    df = pl.DataFrame({"v": ["a", "b"]})
    with pytest.raises(
        ValidationError, match=f"v.*{expected_name} requires a numeric or temporal column"
    ):
        DataFrame[Schema](df)


def test_numeric_validator_rejects_bool_column() -> None:
    """bool is not treated as numeric, so both backends reject it the same way"""

    class Schema(Protocol):
        v: Annotated[bool, Ge(0)]

    df = pl.DataFrame({"v": [True, False]})
    with pytest.raises(ValidationError, match="v.*Ge requires a numeric or temporal column"):
        DataFrame[Schema](df)


def test_numeric_validator_error_sets_column_name() -> None:
    """The dtype rejection is attributed to the column like other validation errors"""

    class Schema(Protocol):
        v: Annotated[str, Ge(0)]

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema](pl.DataFrame({"v": ["a"]}))
    assert exc_info.value.column_name == "v"


def test_bound_validator_accepts_datetime_column() -> None:
    """Datetime columns are orderable, so datetime bounds keep working"""

    class Schema(Protocol):
        v: Annotated[datetime, Ge(datetime(2020, 1, 1))]

    DataFrame[Schema](pl.DataFrame({"v": [datetime(2021, 1, 1)]}))
    with pytest.raises(ValidationError, match="v.*>= 2020-01-01"):
        DataFrame[Schema](pl.DataFrame({"v": [datetime(2019, 1, 1)]}))


@pytest.mark.parametrize(
    "validator, valid, invalid",
    [
        pytest.param(
            Range(date(2020, 1, 1), date(2020, 12, 31)),
            date(2020, 6, 1),
            date(2021, 1, 1),
            id="Range",
        ),
        pytest.param(Ge(date(2020, 1, 1)), date(2020, 1, 1), date(2019, 12, 31), id="Ge"),
        pytest.param(Gt(date(2020, 1, 1)), date(2020, 1, 2), date(2020, 1, 1), id="Gt"),
        pytest.param(Le(date(2020, 1, 1)), date(2020, 1, 1), date(2020, 1, 2), id="Le"),
        pytest.param(Lt(date(2020, 1, 1)), date(2019, 12, 31), date(2020, 1, 1), id="Lt"),
    ],
)
def test_bound_validator_accepts_date_bound_on_date_column(
    validator: Any, valid: date, invalid: date
) -> None:
    """date bounds apply to Date columns"""

    class Schema(Protocol):
        v: Annotated[date, validator]

    DataFrame[Schema](pl.DataFrame({"v": [valid]}))
    with pytest.raises(ValidationError, match=f"Row 0: {invalid}"):
        DataFrame[Schema](pl.DataFrame({"v": [invalid]}))


def test_bound_validator_accepts_date_bound_on_datetime_column() -> None:
    """A date bound reads as midnight on Datetime columns, as it does on pandas datetime64"""

    class Schema(Protocol):
        v: Annotated[datetime, Ge(date(2020, 1, 1))]

    DataFrame[Schema](pl.DataFrame({"v": [datetime(2020, 1, 1)]}))
    with pytest.raises(ValidationError, match="v.*>= 2020-01-01"):
        DataFrame[Schema](pl.DataFrame({"v": [datetime(2019, 12, 31, 23, 59)]}))


def test_range_accepts_datetime_bounds() -> None:
    """Range takes datetime bounds the same way as the one-sided validators"""

    class Schema(Protocol):
        v: Annotated[datetime, Range(datetime(2020, 1, 1), datetime(2020, 12, 31))]

    DataFrame[Schema](pl.DataFrame({"v": [datetime(2020, 6, 1)]}))
    with pytest.raises(ValidationError, match="v.*in range \\[2020-01-01 00:00:00, 2020-12-31"):
        DataFrame[Schema](pl.DataFrame({"v": [datetime(2021, 1, 1)]}))


def test_bound_validator_accepts_decimal_bounds() -> None:
    """Decimal bounds compare exactly against Decimal values"""

    class Schema(Protocol):
        v: Annotated[Any, Range(Decimal("0.1"), Decimal("0.3"))]

    DataFrame[Schema](pl.DataFrame({"v": [Decimal("0.1"), Decimal("0.3")]}))
    with pytest.raises(ValidationError, match="v.*in range \\[0.1, 0.3\\]"):
        DataFrame[Schema](pl.DataFrame({"v": [Decimal("0.30001")]}))


def test_bound_validator_accepts_timedelta_bound() -> None:
    """timedelta bounds apply to Duration columns"""

    class Schema(Protocol):
        v: Annotated[timedelta, Lt(timedelta(hours=1))]

    DataFrame[Schema](pl.DataFrame({"v": [timedelta(minutes=59)]}))
    with pytest.raises(ValidationError, match="v.*< 1:00:00"):
        DataFrame[Schema](pl.DataFrame({"v": [timedelta(hours=1)]}))


def test_bound_validator_accepts_time_bound() -> None:
    """time bounds apply to time-of-day values"""

    class Schema(Protocol):
        v: Annotated[Any, Lt(time(12))]

    DataFrame[Schema](pl.DataFrame({"v": [time(11, 59)]}))
    with pytest.raises(ValidationError, match="v.*< 12:00:00"):
        DataFrame[Schema](pl.DataFrame({"v": [time(12)]}))


def test_bound_validator_rejects_incomparable_bound() -> None:
    """A bound of the wrong kind raises ValidationError instead of a bare polars error"""

    class Schema(Protocol):
        v: Annotated[datetime, Ge(0)]

    with pytest.raises(ValidationError, match="v.*Ge bound 0 cannot be compared"):
        DataFrame[Schema](pl.DataFrame({"v": [datetime(2021, 1, 1)]}))


# Bounds the column's integer dtype cannot hold: every value lies on the same side of them
OUT_OF_DTYPE_BOUND_CASES = [
    pytest.param(pl.UInt8, Range(0, 300), [1, None, 255], None, id="uint8-range-above"),
    pytest.param(pl.UInt8, Range(-1, 10), [1, None, 30], [(2, 30)], id="uint8-range-below"),
    pytest.param(pl.Int8, Range(-200, 200), [-128, 127], None, id="int8-range-both"),
    pytest.param(pl.UInt8, Le(300), [255], None, id="uint8-le-above"),
    pytest.param(pl.UInt8, Lt(300), [255], None, id="uint8-lt-above"),
    pytest.param(pl.UInt8, Ge(-1), [0], None, id="uint8-ge-below"),
    pytest.param(pl.UInt8, Gt(-1), [0], None, id="uint8-gt-below"),
    pytest.param(pl.UInt8, Ge(300), [1, None, 2], [(0, 1), (2, 2)], id="uint8-ge-above"),
    pytest.param(pl.UInt8, Lt(-1), [1], [(0, 1)], id="uint8-lt-below"),
    pytest.param(pl.Int64, Le(2**70), [2**63 - 1], None, id="int64-le-above"),
    pytest.param(pl.Int64, Ge(2**70), [1], [(0, 1)], id="int64-ge-above"),
]


@pytest.mark.parametrize("dtype, validator, values, invalid", OUT_OF_DTYPE_BOUND_CASES)
def test_bound_outside_integer_dtype(
    dtype: pl.DataType, validator: Any, values: list[Any], invalid: list[Any] | None
) -> None:
    """A bound the dtype cannot hold is always met or always violated, not an OverflowError"""

    class Schema(Protocol):
        v: Annotated[int | None, validator]

    df = pl.DataFrame({"v": pl.Series(values, dtype=dtype)})
    if invalid is None:
        DataFrame[Schema](df)
        LazyFrame[Schema](df.lazy()).collect()
        return
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema](df)
    assert exc_info.value.column_name == "v"
    assert exc_info.value.invalid_samples == invalid
    with pytest.raises(ValidationError):
        LazyFrame[Schema](df.lazy()).collect()


def test_lazyframe_rejects_non_numeric_column_at_construction() -> None:
    """Orderability depends only on the dtype, so LazyFrame rejects it without collecting"""

    class Schema(Protocol):
        v: Annotated[str, Ge(0)]

    with pytest.raises(ValidationError, match="v.*Ge requires a numeric or temporal column"):
        LazyFrame[Schema](pl.LazyFrame({"v": ["a"]}))


@pytest.mark.parametrize(
    ("pattern", "value", "valid"),
    [
        (r"^a|b$", "ab", False),
        (r"^a|b$", "b", True),
        (r"(?i)abc", "ABC", True),
        (r"(?m)abc", "x\nabc", False),
    ],
)
def test_regex_validator_matches_pandas_semantics(pattern: str, value: str, valid: bool):
    """Anchored alternation and leading inline flags behave like re.fullmatch"""

    class Schema(Protocol):
        v: Annotated[str, Regex(pattern)]

    df = pl.DataFrame({"v": [value]})
    if valid:
        DataFrame[Schema](df)
    else:
        with pytest.raises(ValidationError, match="v.*pattern"):
            DataFrame[Schema](df)


def test_regex_validator_reports_invalid_pattern_as_validation_error():
    """A pattern the engine cannot compile raises ValidationError, not a raw backend error"""

    class Schema(Protocol):
        v: Annotated[str, Regex("(")]

    with pytest.raises(ValidationError, match=r"v.*invalid regex pattern '\('") as exc_info:
        DataFrame[Schema](pl.DataFrame({"v": ["abc"]}))
    assert exc_info.value.column_name == "v"


def test_regex_validator_invalid_pattern_error_includes_engine_reason():
    """polars spreads its reason over several lines; the actual cause must survive"""

    class Schema(Protocol):
        v: Annotated[str, Regex("(")]

    with pytest.raises(ValidationError, match="unclosed group"):
        DataFrame[Schema](pl.DataFrame({"v": ["abc"]}))


def test_regex_validator_rejects_pattern_that_only_compiles_once_wrapped():
    """`a)|(b` is invalid, but wrapped as `^(?:a)|(b)$` it would compile and match prefixes"""

    class Schema(Protocol):
        v: Annotated[str, Regex("a)|(b")]

    with pytest.raises(ValidationError, match=r"v.*invalid regex pattern"):
        DataFrame[Schema](pl.DataFrame({"v": ["axyz"]}))


def test_regex_validator_accepts_verbose_pattern_ending_in_comment():
    """A trailing comment in verbose mode must not swallow the anchoring group"""

    class Schema(Protocol):
        v: Annotated[str, Regex(r"(?x)[a-z]+  # letters")]

    DataFrame[Schema](pl.DataFrame({"v": ["abc"]}))
    with pytest.raises(ValidationError, match="v.*pattern"):
        DataFrame[Schema](pl.DataFrame({"v": ["abc1"]}))


class OptionalUserIdSchema(Protocol):
    user_id: Annotated[int | None, Unique()]


class FloatScoreSchema(Protocol):
    score: Annotated[float, Unique()]


def test_unique_validator_accepts_single_null():
    """A single null is no duplicate"""
    df = pl.DataFrame({"user_id": [1, None, 2]})
    result = DataFrame[OptionalUserIdSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_unique_validator_rejects_repeated_nulls():
    """Nulls count as equal to each other, so two nulls are duplicates"""
    df = pl.DataFrame({"user_id": [1, None, 2, None]})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[OptionalUserIdSchema](df)
    assert exc_info.value.invalid_samples == [(1, None), (3, None)]


def test_unique_validator_rejects_repeated_nan():
    """NaN counts as equal to itself, so two NaNs are duplicates"""
    df = pl.DataFrame({"score": [1.0, float("nan"), 2.0, float("nan")]})
    with pytest.raises(ValidationError, match="score.*duplicate") as exc_info:
        DataFrame[FloatScoreSchema](df)
    assert [row for row, _ in exc_info.value.invalid_samples] == [1, 3]


def test_unique_validator_rejects_duplicates_on_lazyframe_collect():
    """LazyFrame.collect() runs the same Unique check"""
    lf = pl.LazyFrame({"user_id": [1, 2, 1]})
    with pytest.raises(ValidationError) as exc_info:
        LazyFrame[UserIdSchema](lf).collect()
    assert exc_info.value.invalid_samples == [(0, 1), (2, 1)]


class AnyValueSchema(Protocol):
    v: Annotated[Any | None, Unique()]


# polars < 1.2 stores an all-null struct as a null row, so it cannot express the inputs
requires_struct_validity = pytest.mark.skipif(
    pl.Series([{"a": None}], dtype=pl.Struct({"a": pl.Int64})).null_count() > 0,
    reason="this polars cannot tell a null struct from an all-null one: both inputs become null",
)


@requires_struct_validity
def test_unique_validator_tells_null_struct_from_all_null_struct():
    """An all-null struct is a non-null value, so it differs from a null struct"""
    struct = pl.Struct({"a": pl.Int64})
    df = pl.DataFrame({"v": pl.Series([{"a": None}, None], dtype=struct)})
    result = DataFrame[AnyValueSchema](df)
    assert isinstance(result, pl.DataFrame)


@requires_struct_validity
def test_unique_validator_keeps_struct_null_judgement_consistent():
    """Other duplicates do not make a null and an all-null struct count as duplicates"""
    struct = pl.Struct({"a": pl.Int64})
    df = pl.DataFrame({"v": pl.Series([{"a": None}, None, {"a": 1}, {"a": 1}], dtype=struct)})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert [row for row, _ in exc_info.value.invalid_samples] == [2, 3]


@requires_struct_validity
def test_unique_validator_tells_null_from_all_null_in_nested_struct():
    """A null inner struct differs from an inner struct whose fields are all null"""
    struct = pl.Struct({"a": pl.Struct({"b": pl.Int64})})
    df = pl.DataFrame({"v": pl.Series([{"a": {"b": None}}, {"a": None}, None], dtype=struct)})
    result = DataFrame[AnyValueSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_unique_validator_rejects_repeated_null_and_all_null_structs():
    """Null structs equal each other, and so do all-null structs"""
    struct = pl.Struct({"a": pl.Int64})
    df = pl.DataFrame({"v": pl.Series([{"a": None}, None, {"a": None}, None], dtype=struct)})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert [row for row, _ in exc_info.value.invalid_samples] == [0, 1, 2, 3]


class UnionUniqueSchema(Protocol):
    v: Annotated[int | str | None, Unique()]


def _object_frame(values: list[Any]) -> pl.DataFrame:
    return pl.DataFrame({"v": pl.Series(values, dtype=pl.Object)})


def test_unique_validator_accepts_unique_union_values():
    """A union column is stored as Object, which polars cannot check for duplicates"""
    result = DataFrame[UnionUniqueSchema](_object_frame([1, "a", 2, None]))
    assert isinstance(result, pl.DataFrame)


def test_unique_validator_rejects_duplicate_union_values():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[UnionUniqueSchema](_object_frame([1, "a", 1, None, "a", None]))
    assert str(exc_info.value) == (
        "Column 'v': contains duplicate values\n\n"
        "Sample invalid values (showing first 5 of 6):\n"
        "  Row 0: 1\n"
        "  Row 1: 'a'\n"
        "  Row 2: 1\n"
        "  Row 3: None\n"
        "  Row 4: 'a'"
    )


def test_unique_validator_rejects_duplicate_union_values_on_lazyframe_collect():
    lf = _object_frame([1, "a", 1]).lazy()
    with pytest.raises(ValidationError) as exc_info:
        LazyFrame[UnionUniqueSchema](lf).collect()
    assert exc_info.value.invalid_samples == [(0, 1), (2, 1)]


class FloatOrStrUniqueSchema(Protocol):
    v: Annotated[float | str, Unique()]


def test_unique_validator_rejects_repeated_nan_in_union_values():
    """NaN counts as equal to itself, as in non-union columns"""
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[FloatOrStrUniqueSchema](_object_frame([float("nan"), "a", float("nan")]))
    assert [row for row, _ in exc_info.value.invalid_samples] == [0, 2]


def test_unique_validator_rejects_duplicate_unhashable_object_values():
    """Lists and dicts in an Object column are compared by equality, as pandas does"""
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](_object_frame([[1], {"a": 1}, [2], [1], {"a": 1}]))
    assert [row for row, _ in exc_info.value.invalid_samples] == [0, 1, 3, 4]


def test_unique_validator_accepts_unique_unhashable_object_values():
    result = DataFrame[AnyValueSchema](_object_frame([[1], {"a": 1}, [2], "x"]))
    assert isinstance(result, pl.DataFrame)


def test_unique_validator_handles_object_values_with_ambiguous_truth():
    """pd.NA != pd.NA has no boolean value, so it must not be used to detect NaN"""
    pd = pytest.importorskip("pandas")
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](_object_frame([pd.NA, 1, pd.NA]))
    assert [row for row, _ in exc_info.value.invalid_samples] == [0, 2]


class RowNamedSchema(Protocol):
    __row__: Annotated[int, Ge(0)]


def test_validator_error_on_a_column_named_like_the_sample_row_index():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[RowNamedSchema](pl.DataFrame({"__row__": [1, -1]}))
    assert exc_info.value.invalid_samples == [(1, -1)]


# polars 1.x cannot check nested values for duplicates as a Series, and fails or panics on
# fixed-size arrays and on lists of structs; every version must give polars 2.2's judgement


def test_unique_validator_accepts_distinct_arrays():
    df = pl.DataFrame({"v": pl.Series([[1, 2], [1, 3]], dtype=pl.Array(pl.Int64, 2))})
    result = DataFrame[AnyValueSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_unique_validator_rejects_duplicate_arrays():
    df = pl.DataFrame({"v": pl.Series([[1, 2], [1, 3], [1, 2]], dtype=pl.Array(pl.Int64, 2))})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert exc_info.value.invalid_samples == [(0, [1, 2]), (2, [1, 2])]


def test_unique_validator_rejects_duplicate_nested_arrays():
    dtype = pl.Array(pl.Array(pl.Int64, 1), 2)
    df = pl.DataFrame({"v": pl.Series([[[1], [2]], [[1], [3]], [[1], [2]]], dtype=dtype)})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert [row for row, _ in exc_info.value.invalid_samples] == [0, 2]


def test_unique_validator_accepts_distinct_structs_with_array_field():
    struct = pl.Struct({"x": pl.Array(pl.Int64, 2)})
    df = pl.DataFrame({"v": pl.Series([{"x": [1, 2]}, {"x": [1, 3]}], dtype=struct)})
    result = DataFrame[AnyValueSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_unique_validator_rejects_duplicate_structs_with_array_field():
    struct = pl.Struct({"x": pl.Array(pl.Int64, 2)})
    df = pl.DataFrame({"v": pl.Series([{"x": [1, 2]}, {"x": [1, 3]}, {"x": [1, 2]}], dtype=struct)})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert [row for row, _ in exc_info.value.invalid_samples] == [0, 2]


def test_unique_validator_rejects_duplicate_lists():
    df = pl.DataFrame({"v": pl.Series([[1], [2], None, [1], None], dtype=pl.List(pl.Int64))})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert exc_info.value.invalid_samples == [(0, [1]), (2, None), (3, [1]), (4, None)]


def test_unique_validator_rejects_lists_with_repeated_nan():
    """NaN counts as equal to itself inside a list too"""
    df = pl.DataFrame({"v": pl.Series([[float("nan")], [1.0], [float("nan")]])})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert [row for row, _ in exc_info.value.invalid_samples] == [0, 2]


def test_unique_validator_accepts_distinct_lists_of_arrays():
    dtype = pl.List(pl.Array(pl.Int64, 2))
    df = pl.DataFrame({"v": pl.Series([[[1, 2]], [[1, 3]], []], dtype=dtype)})
    result = DataFrame[AnyValueSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_unique_validator_rejects_duplicate_lists_of_arrays():
    dtype = pl.List(pl.Array(pl.Int64, 2))
    df = pl.DataFrame({"v": pl.Series([[[1, 2]], [[1, 3]], [[1, 2]]], dtype=dtype)})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert [row for row, _ in exc_info.value.invalid_samples] == [0, 2]


def test_unique_validator_accepts_distinct_lists_of_structs():
    df = pl.DataFrame({"v": pl.Series([[{"a": 1}], [{"a": 2}], [{"a": 1}, {"a": 2}]])})
    result = DataFrame[AnyValueSchema](df)
    assert isinstance(result, pl.DataFrame)


def test_unique_validator_rejects_duplicate_lists_of_structs():
    df = pl.DataFrame({"v": pl.Series([[{"a": 1}], [{"a": 2}], [{"a": 1}]])})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert exc_info.value.invalid_samples == [(0, [{"a": 1}]), (2, [{"a": 1}])]


def test_unique_validator_rejects_lists_of_structs_with_repeated_nan():
    nan = float("nan")
    df = pl.DataFrame({"v": pl.Series([[{"a": nan}], [{"a": 1.0}], [{"a": nan}]])})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert [row for row, _ in exc_info.value.invalid_samples] == [0, 2]


@requires_struct_validity
def test_unique_validator_tells_null_struct_from_all_null_struct_in_list():
    struct = pl.Struct({"a": pl.Int64})
    df = pl.DataFrame({"v": pl.Series([[{"a": None}], [None]], dtype=pl.List(struct))})
    result = DataFrame[AnyValueSchema](df)
    assert isinstance(result, pl.DataFrame)


@pytest.mark.parametrize(
    "dtype",
    [
        pl.List(pl.Date),
        pl.List(pl.Datetime("ns", "UTC")),
        pl.List(pl.Duration("us")),
        pl.Array(pl.Date, 1),
        pl.List(pl.Enum(["x", "y"])),
    ],
)
def test_unique_validator_rejects_duplicate_lists_of_temporal_and_enum_values(
    dtype: pl.List | pl.Array,
) -> None:
    first, second = {
        pl.Date: (date(2020, 1, 1), date(2021, 1, 1)),
        pl.Datetime: (
            datetime(2020, 1, 1, tzinfo=UTC),
            datetime(2021, 1, 1, tzinfo=UTC),
        ),
        pl.Duration: (timedelta(days=1), timedelta(days=2)),
        pl.Enum: ("x", "y"),
    }[dtype.inner.base_type()]
    df = pl.DataFrame({"v": pl.Series([[first], [second], [first], None], dtype=dtype)})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert [row for row, _ in exc_info.value.invalid_samples] == [0, 2]


def test_unique_validator_rejects_duplicate_lists_of_nulls():
    df = pl.DataFrame({"v": pl.Series([[None], [], [None], None], dtype=pl.List(pl.Null))})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert [row for row, _ in exc_info.value.invalid_samples] == [0, 2]


@pytest.mark.parametrize(
    ("dtype", "data"),
    [
        (pl.List(pl.List(pl.Datetime("ns"))), [[[0]], [[1]], [[1]]]),
        (pl.List(pl.Struct({"a": pl.Duration("ns")})), [[{"a": 0}], [{"a": 1}], [{"a": 1}]]),
        (pl.List(pl.Struct({"a": pl.Time})), [[{"a": 0}], [{"a": 1}], [{"a": 1}]]),
        (pl.Array(pl.Array(pl.Datetime("ns", "UTC"), 1), 1), [[[0]], [[1]], [[1]]]),
    ],
)
def test_unique_validator_tells_nested_temporal_values_apart_by_a_nanosecond(
    dtype: pl.DataType, data: list[Any]
) -> None:
    """Python datetimes, times and timedeltas stop at microseconds; polars keeps nanoseconds"""
    df = pl.DataFrame({"v": pl.Series(data).cast(dtype)})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyValueSchema](df)
    assert [row for row, _ in exc_info.value.invalid_samples] == [1, 2]


# MinLen, MaxLen and Regex check a Categorical or Enum column's strings, as on a String column


def _string_validator_frame(dtype: Any, values: list[str | None]) -> pl.DataFrame:
    return pl.DataFrame({"c": pl.Series(values, dtype=dtype)})


STRING_DTYPES = [pl.Categorical, pl.Enum(["a", "aa", "aaa", "b"])]
STRING_VALIDATORS = [MinLen(2), MaxLen(2), Regex("a+")]


@pytest.mark.parametrize("dtype", STRING_DTYPES)
@pytest.mark.parametrize("validator", STRING_VALIDATORS)
def test_string_validators_accept_valid_categorical_strings(dtype: Any, validator: Any):
    schema = make_dataclass("S", [("c", Annotated[Any | None, validator])])
    df = _string_validator_frame(dtype, ["aa", None, "aa"])
    result = DataFrame[schema](df)
    assert isinstance(result, pl.DataFrame)


@pytest.mark.parametrize("dtype", STRING_DTYPES)
@pytest.mark.parametrize(
    ("validator", "message", "invalid_samples"),
    [
        (MinLen(2), "shorter than minimum length", [(0, "a"), (3, "b")]),
        (MaxLen(2), "longer than maximum length", [(2, "aaa")]),
        (Regex("a+"), "don't match the pattern", [(3, "b")]),
    ],
)
def test_string_validators_reject_invalid_categorical_strings(
    dtype: Any, validator: Any, message: str, invalid_samples: list[tuple[int, str]]
):
    schema = make_dataclass("S", [("c", Annotated[Any | None, validator])])
    df = _string_validator_frame(dtype, ["a", "aa", "aaa", "b", None])
    with pytest.raises(ValidationError, match=message) as exc_info:
        DataFrame[schema](df)
    assert exc_info.value.invalid_samples == invalid_samples


@pytest.mark.parametrize(
    ("annotation", "dtype"),
    [
        (pl.Categorical, pl.Categorical),
        (pl.Enum(["a", "aa", "aaa", "b"]), pl.Enum(["a", "aa", "aaa", "b"])),
    ],
)
def test_string_validators_check_categorical_columns_annotated_with_their_dtype(
    annotation: Any, dtype: Any
):
    schema = make_dataclass("S", [("c", Annotated[annotation, MinLen(2), Regex("a+")])])
    assert isinstance(
        DataFrame[schema](_string_validator_frame(dtype, ["aa", "aaa"])), pl.DataFrame
    )
    with pytest.raises(ValidationError, match="shorter than minimum length"):
        DataFrame[schema](_string_validator_frame(dtype, ["aa", "a"]))


# Bounds on float columns are compared rounded to the column's precision; the pandas backend
# reads them the same way: https://github.com/kitagry/pavise/issues/163
FLOAT32_MAX = float(np.finfo(np.float32).max)
FLOAT32_TENTH = float(np.float32(0.1))  # 0.10000000149..., above 0.1
# Halfway between the largest float32 and the next power of two, so it rounds to infinity
HALFWAY_TO_INFINITY = 3.4028235677973366e38
NEAR_FLOAT32_MAX = 3.4024096038173265e38
NEAR_FLOAT32_MAX_ROUNDED = float(np.float32(NEAR_FLOAT32_MAX))  # below NEAR_FLOAT32_MAX


def _check_bound(series: pl.Series, bound: Any, passes: bool) -> None:
    schema = make_dataclass("Schema", [("value", Annotated[float, bound])])
    df = pl.DataFrame({"value": series})
    if passes:
        DataFrame[schema](df)
    else:
        with pytest.raises(ValidationError, match="value"):
            DataFrame[schema](df)


@pytest.mark.parametrize(
    ("bound", "value", "passes"),
    [
        pytest.param(Le(0.1), FLOAT32_TENTH, True, id="float"),
        pytest.param(Lt(0.1), FLOAT32_TENTH, False, id="strict-float"),
        pytest.param(Le(np.float64(0.1)), FLOAT32_TENTH, True, id="numpy-float64"),
        pytest.param(Ge(2**24 + 1), 2.0**24, True, id="int"),
        pytest.param(Gt(2**24 + 1), 2.0**24, False, id="strict-int"),
        # Bound names neither numpy numbers nor Fraction, which pavise accepts at runtime
        pytest.param(Ge(np.int64(2**24 + 1)), 2.0**24, True, id="numpy-int64"),  # pyright: ignore[reportArgumentType]
        pytest.param(Le(Decimal("0.1")), FLOAT32_TENTH, True, id="decimal"),
        pytest.param(Lt(Decimal("0.1")), FLOAT32_TENTH, False, id="strict-decimal"),
        pytest.param(Le(Fraction(1, 10)), FLOAT32_TENTH, True, id="fraction"),  # pyright: ignore[reportArgumentType]
        pytest.param(Ge(math.nextafter(FLOAT32_MAX, math.inf)), FLOAT32_MAX, True, id="above-max"),
        pytest.param(Ge(NEAR_FLOAT32_MAX), NEAR_FLOAT32_MAX_ROUNDED, True, id="near-max"),
        pytest.param(Le(HALFWAY_TO_INFINITY), math.inf, True, id="to-infinity"),
        pytest.param(Range(-HALFWAY_TO_INFINITY, 0.0), -math.inf, True, id="range-to-infinity"),
        # Integers beyond the 64-bit ones, which polars cannot take as literals:
        # https://github.com/kitagry/pavise/issues/169
        pytest.param(Ge(2**64), 1.0, False, id="int-2**64"),
        pytest.param(Le(2**100), float(2**100), True, id="int-2**100"),
        pytest.param(Ge(2**128 - 2**103), FLOAT32_MAX, False, id="int-to-infinity"),
        pytest.param(Ge(2**128 - 2**103), math.inf, True, id="int-to-infinity-holds"),
        pytest.param(Le(10**400), math.inf, True, id="int-beyond-float64"),
        pytest.param(Ge(-(10**400)), -math.inf, True, id="negative-int-beyond-float64"),
    ],
)
def test_bounds_on_single_precision_columns_are_rounded_to_single_precision(
    bound: Any, value: float, passes: bool
) -> None:
    _check_bound(pl.Series([value], dtype=pl.Float32), bound, passes)


@pytest.mark.parametrize(
    ("bound", "value", "passes"),
    [
        # 0.1 is the double nearest to Decimal("0.1"), and lies above it
        pytest.param(Le(Decimal("0.1")), 0.1, True, id="decimal"),
        pytest.param(Lt(Decimal("0.1")), 0.1, False, id="strict-decimal"),
        pytest.param(Le(Fraction(1, 10)), 0.1, True, id="fraction"),  # pyright: ignore[reportArgumentType]
        pytest.param(Ge(2**64), 1.0, False, id="int-2**64"),
        pytest.param(Ge(2**127), float(2**127), True, id="int-2**127"),
        pytest.param(Gt(2**127), float(2**127), False, id="strict-int-2**127"),
        pytest.param(Le(10**400), math.inf, True, id="int-beyond-float64"),
        pytest.param(Gt(10**400), 1.7976931348623157e308, False, id="strict-int-beyond-float64"),
    ],
)
def test_bounds_on_double_precision_columns_are_rounded_to_double_precision(
    bound: Any, value: float, passes: bool
) -> None:
    _check_bound(pl.Series([value], dtype=pl.Float64), bound, passes)
