import math
import warnings
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from typing import Annotated, Any, Protocol

import numpy as np
import pandas as pd
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame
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
    df = pd.DataFrame({"age": [25, 30, 45, 100]})
    result = DataFrame[AgeSchema](df)
    assert isinstance(result, pd.DataFrame)


def test_range_validator_rejects_values_below_minimum():
    """Range validator rejects values below the minimum"""
    df = pd.DataFrame({"age": [25, -5, 30]})
    with pytest.raises(ValidationError, match="age.*range"):
        DataFrame[AgeSchema](df)


def test_range_validator_rejects_values_above_maximum():
    """Range validator rejects values above the maximum"""
    df = pd.DataFrame({"age": [25, 200, 30]})
    with pytest.raises(ValidationError, match="age.*range"):
        DataFrame[AgeSchema](df)


def test_unique_validator_accepts_unique_values():
    """Unique validator accepts columns with all unique values"""
    df = pd.DataFrame({"user_id": [1, 2, 3, 4]})
    result = DataFrame[UserIdSchema](df)
    assert isinstance(result, pd.DataFrame)


def test_unique_validator_rejects_duplicate_values():
    """Unique validator rejects columns with duplicate values"""
    df = pd.DataFrame({"user_id": [1, 2, 2, 3]})
    with pytest.raises(ValidationError, match="user_id.*duplicate"):
        DataFrame[UserIdSchema](df)


def test_in_validator_accepts_allowed_values():
    """In validator accepts values within the allowed set"""
    df = pd.DataFrame({"status": ["pending", "approved", "rejected", "pending"]})
    result = DataFrame[StatusSchema](df)
    assert isinstance(result, pd.DataFrame)


def test_in_validator_rejects_disallowed_values():
    """In validator rejects values not in the allowed set"""
    df = pd.DataFrame({"status": ["pending", "invalid", "approved"]})
    with pytest.raises(ValidationError, match="status.*allowed values"):
        DataFrame[StatusSchema](df)


@pytest.mark.parametrize(
    ("annotation", "values", "dtype"),
    [
        pytest.param(Annotated[str | None, In(["a", "b"])], ["a", None, "b"], None, id="str-none"),
        pytest.param(Annotated[float | None, In([1.0, 2.0])], [1.0, np.nan], None, id="float-nan"),
        pytest.param(Annotated[int | None, In([1, 2])], [1, None, 2], "Int64", id="Int64-na"),
        pytest.param(Annotated[str | None, In(["a"])], ["a", None], "string", id="string-na"),
    ],
)
def test_in_validator_ignores_null_in_optional_column(
    annotation: Any, values: list[Any], dtype: Any
) -> None:
    """In validator skips nulls in Optional columns like the comparison validators do"""
    schema = type("Schema", (), {"__annotations__": {"v": annotation}})
    df = pd.DataFrame({"v": pd.Series(values, dtype=dtype)})
    DataFrame[schema](df)


def test_in_validator_still_rejects_null_in_non_optional_column() -> None:
    """Nulls in a non-Optional column are rejected by the null check, not by In"""

    class Schema(Protocol):
        v: Annotated[str, In(["a"])]

    with pytest.raises(ValidationError, match="v.*non-optional but contains null"):
        DataFrame[Schema](pd.DataFrame({"v": ["a", None]}))


_DAY = date(2024, 1, 1)


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize("unit", ["s", "us", "ns"])
@pytest.mark.parametrize("py_type", [date, datetime])
def test_in_validator_matches_a_date_with_midnight_on_a_datetime64_column(
    unit: str, py_type: type
) -> None:
    """A date in In is midnight of that day on a datetime64 column, as a date bound is"""
    schema = type("Schema", (), {"__annotations__": {"v": Annotated[py_type, In([_DAY])]}})
    df = pd.DataFrame({"v": pd.Series([datetime(2024, 1, 1)], dtype=f"datetime64[{unit}]")})
    DataFrame[schema](df)


@pytest.mark.filterwarnings("error::FutureWarning")
def test_in_validator_rejects_other_times_of_an_allowed_date() -> None:
    """Only midnight matches a date; other times of the day do not"""

    class Schema(Protocol):
        v: Annotated[datetime, In([_DAY])]

    df = pd.DataFrame({"v": [datetime(2024, 1, 1), datetime(2024, 1, 1, 12)]})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema](df)
    assert exc_info.value.invalid_samples == [(1, datetime(2024, 1, 1, 12))]


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param([datetime(2024, 1, 1)], id="datetime"),
        pytest.param([pd.Timestamp(2024, 1, 1)], id="Timestamp"),
        pytest.param([np.datetime64("2024-01-01T00:00")], id="datetime64"),
        # out of the nanosecond range, so it must not stop the other values from matching
        pytest.param([date(1, 1, 1), _DAY], id="out-of-bounds-date"),
        pytest.param([None, _DAY], id="none"),
    ],
)
def test_in_validator_matches_datetime_values_on_a_datetime64_column(allowed: list[Any]) -> None:
    class Schema(Protocol):
        v: Annotated[date | None, In(allowed)]

    DataFrame[Schema](pd.DataFrame({"v": pd.to_datetime([datetime(2024, 1, 1), None])}))


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param(["2024-01-01"], id="str"),
        pytest.param([20240101], id="int"),
    ],
)
def test_in_validator_never_matches_non_datetime_values_on_a_datetime64_column(
    allowed: list[Any],
) -> None:
    """Values that are not dates or datetimes never match, whatever pandas could cast them to"""

    class Schema(Protocol):
        v: Annotated[date, In(allowed)]

    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](pd.DataFrame({"v": pd.to_datetime(["2024-01-01"])}))


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param([_DAY], id="date"),
        pytest.param([datetime(2024, 1, 1)], id="naive-datetime"),
        pytest.param(["2024-01-01"], id="str"),
    ],
)
def test_in_validator_never_matches_naive_values_on_a_tz_aware_column(allowed: list[Any]) -> None:
    """A naive value names no instant, so it matches no value of a tz-aware column"""

    class Schema(Protocol):
        v: Annotated[datetime, In(allowed)]

    df = pd.DataFrame({"v": pd.to_datetime(["2024-01-01"]).tz_localize("UTC")})
    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](df)


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize(
    ("unit", "allowed"),
    [
        pytest.param("s", datetime(2024, 1, 1, 0, 0, 0, 500), id="datetime-on-s"),
        pytest.param("us", pd.Timestamp(2024, 1, 1, nanosecond=1), id="Timestamp-on-us"),
    ],
)
def test_in_validator_never_matches_a_value_finer_than_the_column_unit(
    unit: str, allowed: Any
) -> None:
    """isin would round the value to the column's unit; polars matches no such value either"""

    class Schema(Protocol):
        v: Annotated[datetime, In([allowed])]

    df = pd.DataFrame({"v": pd.Series([datetime(2024, 1, 1)], dtype=f"datetime64[{unit}]")})
    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](df)


def _timedeltas(storage: str) -> pd.Series:
    """One day stored as the named timedelta dtype, numpy's or pyarrow's."""
    if storage.startswith("duration"):
        pa = pytest.importorskip("pyarrow")
        return pd.Series([timedelta(days=1)], dtype=pd.ArrowDtype(pa.duration(storage[9:-1])))
    return pd.Series([timedelta(days=1)]).astype(storage)


_TIMEDELTA_STORAGES = [
    "timedelta64[s]",
    "timedelta64[us]",
    "timedelta64[ns]",
    "duration[s]",
    "duration[us]",
    "duration[ns]",
]


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize("storage", _TIMEDELTA_STORAGES)
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param([np.timedelta64(1, "D")], id="days"),
        pytest.param([np.timedelta64(1, "W"), np.timedelta64(86_400, "s")], id="weeks-and-seconds"),
        # With another value, so that typing's cache of Annotated does not compare this In with
        # the one of a day, which numpy cannot do between days and picoseconds
        pytest.param([np.timedelta64(86_400 * 10**12, "ps"), timedelta(days=3)], id="picoseconds"),
        pytest.param([timedelta(days=1)], id="timedelta"),
        pytest.param([pd.Timedelta(days=1)], id="Timedelta"),
        pytest.param(
            [np.timedelta64("NaT", "us"), np.timedelta64(1, "M"), np.timedelta64(1, "D")],
            id="NaT-and-months",
        ),
    ],
)
def test_in_validator_matches_numpy_timedeltas_of_equal_length_on_a_timedelta_column(
    storage: str, allowed: list[Any]
) -> None:
    """As on polars: https://github.com/kitagry/pavise/issues/186"""

    class Schema(Protocol):
        v: Annotated[timedelta, In(allowed)]

    DataFrame[Schema](pd.DataFrame({"v": _timedeltas(storage)}))


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize("storage", _TIMEDELTA_STORAGES)
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param(np.timedelta64(1, "M"), id="month"),
        pytest.param(np.timedelta64("NaT", "us"), id="NaT"),
        pytest.param(np.timedelta64(86_400_000_000_001, "ns"), id="finer"),
        pytest.param(np.timedelta64(86_400 * 10**12 + 1, "ps"), id="finer-than-ns"),
        pytest.param(np.timedelta64(2, "D"), id="other-length"),
    ],
)
def test_in_validator_never_matches_other_numpy_timedeltas_on_a_timedelta_column(
    storage: str, allowed: Any
) -> None:
    """isin would round a value finer than the column's unit, and refuses some of these:
    https://github.com/kitagry/pavise/issues/186"""

    class Schema(Protocol):
        v: Annotated[timedelta, In([allowed])]

    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](pd.DataFrame({"v": _timedeltas(storage)}))


def _arrow_timestamps(tz: str | None = None) -> pd.Series:
    pa = pytest.importorskip("pyarrow")
    return pd.Series([datetime(2024, 1, 1)], dtype=pd.ArrowDtype(pa.timestamp("us", tz)))


@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param([_DAY], id="date"),
        pytest.param([datetime(2024, 1, 1)], id="datetime"),
    ],
)
def test_in_validator_matches_a_date_on_an_arrow_timestamp_column(allowed: list[Any]) -> None:
    class Schema(Protocol):
        v: Annotated[datetime, In(allowed)]

    DataFrame[Schema](pd.DataFrame({"v": _arrow_timestamps()}))


@pytest.mark.filterwarnings("error::FutureWarning")
def test_in_validator_matches_aware_values_on_a_tz_aware_column() -> None:
    class Schema(Protocol):
        v: Annotated[datetime, In([datetime(2024, 1, 1, 9, tzinfo=timezone(timedelta(hours=9)))])]

    DataFrame[Schema](pd.DataFrame({"v": pd.to_datetime(["2024-01-01"]).tz_localize("UTC")}))


def _arrow_column(arrow_type: str, values: list[Any]) -> pd.DataFrame:
    """A one-column frame of the values stored as the named pyarrow type."""
    pa = pytest.importorskip("pyarrow")
    types = {
        "timestamp[s]": pa.timestamp("s"),
        "timestamp[us]": pa.timestamp("us"),
        "timestamp[us, tz=UTC]": pa.timestamp("us", "UTC"),
        "date32": pa.date32(),
        "date64": pa.date64(),
    }
    return pd.DataFrame({"v": pd.Series(values, dtype=pd.ArrowDtype(types[arrow_type]))})


@pytest.mark.parametrize("arrow_type", ["timestamp[s]", "timestamp[us]"])
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param([_DAY], id="date"),
        pytest.param([datetime(2024, 1, 1)], id="datetime"),
        pytest.param([pd.Timestamp(2024, 1, 1)], id="Timestamp"),
        pytest.param([np.datetime64("2024-01-01T00:00")], id="datetime64"),
        pytest.param([date(1, 1, 1), _DAY], id="far-date"),
        pytest.param([None, _DAY], id="none"),
    ],
)
def test_in_validator_matches_datetime_values_on_an_arrow_timestamp_column(
    arrow_type: str, allowed: list[Any]
) -> None:
    class Schema(Protocol):
        v: Annotated[datetime | None, In(allowed)]

    DataFrame[Schema](_arrow_column(arrow_type, [datetime(2024, 1, 1), None]))


@pytest.mark.parametrize(
    ("arrow_type", "allowed"),
    [
        pytest.param("timestamp[us]", "2024-01-01", id="str"),
        pytest.param("timestamp[us]", 1_704_067_200_000_000, id="int"),
        pytest.param("timestamp[s]", datetime(2024, 1, 1, 0, 0, 0, 500), id="finer-datetime"),
        pytest.param("timestamp[us]", pd.Timestamp(2024, 1, 1, nanosecond=1), id="finer-Timestamp"),
        pytest.param("timestamp[us, tz=UTC]", _DAY, id="date-on-aware"),
        pytest.param("timestamp[us, tz=UTC]", datetime(2024, 1, 1), id="naive-on-aware"),
        pytest.param("timestamp[us, tz=UTC]", "2024-01-01", id="str-on-aware"),
        pytest.param("timestamp[us]", datetime(2024, 1, 1, tzinfo=UTC), id="aware-on-naive"),
    ],
)
def test_in_validator_never_matches_other_values_on_an_arrow_timestamp_column(
    arrow_type: str, allowed: Any
) -> None:
    """As on a datetime64 column: pyarrow would cast these values or refuse to compare them"""

    class Schema(Protocol):
        v: Annotated[datetime, In([allowed])]

    aware = "tz=" in arrow_type
    day = datetime(2024, 1, 1, tzinfo=UTC if aware else None)
    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](_arrow_column(arrow_type, [day]))


def test_in_validator_matches_aware_values_on_an_aware_arrow_timestamp_column() -> None:
    class Schema(Protocol):
        v: Annotated[datetime, In([datetime(2024, 1, 1, 9, tzinfo=timezone(timedelta(hours=9)))])]

    DataFrame[Schema](_arrow_column("timestamp[us, tz=UTC]", [datetime(2024, 1, 1, tzinfo=UTC)]))


@pytest.mark.parametrize("arrow_type", ["date32", "date64"])
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param([_DAY], id="date"),
        # A datetime at midnight matches as on a datetime64 date column, until
        # https://github.com/kitagry/pavise/issues/147 settles datetimes on date columns
        pytest.param([datetime(2024, 1, 1)], id="midnight-datetime"),
        pytest.param([pd.Timestamp(2024, 1, 1)], id="midnight-Timestamp"),
        pytest.param([np.datetime64("2024-01-01")], id="datetime64"),
        pytest.param([date(1, 1, 1), _DAY], id="far-date"),
        # pandas holds it as a Timestamp, but no Python date can stand for it
        pytest.param([np.datetime64("300000-01-01"), _DAY], id="datetime64-beyond-date"),
        pytest.param([None, _DAY], id="none"),
    ],
)
def test_in_validator_matches_date_values_on_an_arrow_date_column(
    arrow_type: str, allowed: list[Any]
) -> None:
    class Schema(Protocol):
        v: Annotated[date | None, In(allowed)]

    DataFrame[Schema](_arrow_column(arrow_type, [_DAY, None]))


@pytest.mark.parametrize("arrow_type", ["date32", "date64"])
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param("2024-01-01", id="str"),
        pytest.param(19723, id="int"),
        pytest.param(datetime(2024, 1, 1, 12), id="noon-datetime"),
        pytest.param(np.datetime64("2024-01-01T12:00"), id="noon-datetime64"),
        pytest.param(datetime(2024, 1, 1, tzinfo=UTC), id="aware-datetime"),
    ],
)
def test_in_validator_never_matches_other_values_on_an_arrow_date_column(
    arrow_type: str, allowed: Any
) -> None:
    """pyarrow would cast these to a date, dropping the time"""

    class Schema(Protocol):
        v: Annotated[date, In([allowed])]

    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](_arrow_column(arrow_type, [_DAY]))


def _date_column(storage: str, values: list[Any]) -> pd.DataFrame:
    if storage == "datetime64":
        return pd.DataFrame({"v": pd.Series(values, dtype="datetime64[s]")})
    if storage == "object":
        return pd.DataFrame({"v": pd.Series(values, dtype=object)})
    return _arrow_column(storage, values)


_DATE_STORAGES = ["datetime64", "date32", "object"]


@pytest.mark.parametrize("storage", _DATE_STORAGES)
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param(_DAY, id="date"),
        pytest.param(datetime(2024, 1, 1), id="datetime"),
        pytest.param(pd.Timestamp(2024, 1, 1), id="Timestamp"),
        pytest.param(np.datetime64("2024-01-01"), id="datetime64"),
    ],
)
def test_in_validator_matches_a_midnight_datetime_on_a_date_column(
    storage: str, allowed: Any
) -> None:
    """A naive datetime at midnight is the date of that day on a date column, however stored"""

    class Schema(Protocol):
        v: Annotated[date | None, In([allowed])]

    DataFrame[Schema](_date_column(storage, [_DAY, None]))


@pytest.mark.parametrize("storage", _DATE_STORAGES)
@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param(datetime(2024, 1, 1, 12), id="noon"),
        pytest.param(pd.Timestamp(2024, 1, 1, nanosecond=1), id="Timestamp-past-midnight"),
        pytest.param(np.datetime64("2024-01-01T12:00"), id="datetime64-noon"),
        pytest.param(datetime(2024, 1, 1, tzinfo=UTC), id="aware-midnight"),
        pytest.param("2024-01-01", id="str"),
    ],
)
def test_in_validator_never_matches_other_datetimes_on_a_date_column(
    storage: str, allowed: Any
) -> None:
    class Schema(Protocol):
        v: Annotated[date, In([allowed])]

    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](_date_column(storage, [_DAY]))


def test_in_validator_keeps_matching_datetimes_on_an_object_column() -> None:
    """The date added for a midnight datetime must not stop the datetime itself from matching"""

    class Schema(Protocol):
        v: Annotated[date, In([datetime(2024, 1, 1)])]

    DataFrame[Schema](_date_column("object", [_DAY, datetime(2024, 1, 1)]))


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(datetime(2024, 1, 1), id="datetime"),
        pytest.param(pd.Timestamp(2024, 1, 1), id="Timestamp"),
    ],
)
def test_in_validator_matches_a_date_on_midnight_datetimes_of_an_object_column(
    value: Any,
) -> None:
    """A date means midnight of that day on datetime values, as on a datetime64 column"""

    class Schema(Protocol):
        v: Annotated[date, In([_DAY])]

    DataFrame[Schema](_date_column("object", [_DAY, value]))


def test_in_validator_never_matches_a_date_on_other_datetimes_of_an_object_column() -> None:
    class Schema(Protocol):
        v: Annotated[date, In([_DAY])]

    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](_date_column("object", [datetime(2024, 1, 1, 12)]))
    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](_date_column("object", [datetime(2024, 1, 1, tzinfo=UTC)]))


_NOON = datetime(2024, 1, 1, 12)
_AWARE_NOON = datetime(2024, 1, 1, 12, tzinfo=UTC)


def _date_column_at_times(storage: str, value: datetime) -> pd.Series:
    """A column of the date-typed storages that also hold times, holding ``value``."""
    if storage == "datetime64":
        return pd.Series([value]).astype("datetime64[ns, UTC]" if value.tzinfo else "M8[ns]")
    if storage == "object":
        return pd.Series([value], dtype=object)
    import pyarrow as pa

    return pd.Series([value], dtype=pd.ArrowDtype(pa.timestamp("us", value.tzinfo and "UTC")))


_TIMED_DATE_STORAGES = ["datetime64", "timestamp", "object"]
# Datetimes naming the column's value exactly, other than at midnight
_DATETIMES_AT_THE_VALUE = [
    pytest.param(_NOON, _NOON, id="datetime"),
    pytest.param(_NOON, pd.Timestamp(_NOON), id="Timestamp"),
    pytest.param(_NOON, np.datetime64("2024-01-01T12:00"), id="datetime64"),
    pytest.param(_AWARE_NOON, _AWARE_NOON, id="aware-datetime"),
    pytest.param(_AWARE_NOON, pd.Timestamp(_AWARE_NOON), id="aware-Timestamp"),
    pytest.param(datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC), id="aware-0h"),
]


@pytest.mark.parametrize("storage", _TIMED_DATE_STORAGES)
@pytest.mark.parametrize(("value", "allowed"), _DATETIMES_AT_THE_VALUE)
def test_in_validator_never_matches_other_datetimes_on_a_date_column_holding_times(
    storage: str, value: datetime, allowed: Any
) -> None:
    """
    Only dates and naive midnights match on a date column, even one holding the same datetime:
    https://github.com/kitagry/pavise/issues/167
    """

    class Schema(Protocol):
        v: Annotated[date | None, In([allowed])]

    df = pd.DataFrame({"v": _date_column_at_times(storage, value)})
    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](df)


@pytest.mark.parametrize("storage", _TIMED_DATE_STORAGES)
def test_in_validator_still_matches_midnight_on_a_date_column_holding_times(
    storage: str,
) -> None:
    class Schema(Protocol):
        v: Annotated[date, In([_DAY, datetime(2024, 1, 2)])]

    values = pd.concat(
        [
            _date_column_at_times(storage, datetime(2024, 1, 1)),
            _date_column_at_times(storage, datetime(2024, 1, 2)),
        ],
        ignore_index=True,
    )
    DataFrame[Schema](pd.DataFrame({"v": values}))
    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](pd.DataFrame({"v": _date_column_at_times(storage, _NOON)}))


def test_in_validator_never_matches_other_datetimes_on_a_date_index() -> None:
    class Schema(Protocol):
        __index__: Annotated[date, In([_NOON])]
        x: int

    with pytest.raises(ValidationError, match="Index.*allowed values"):
        DataFrame[Schema](pd.DataFrame({"x": [1]}, index=pd.DatetimeIndex([_NOON])))


def test_in_validator_never_matches_other_datetimes_on_a_date_level_of_a_multiindex() -> None:
    class Schema(Protocol):
        __index__: Annotated[tuple[date, date], In([_NOON, _DAY])]
        x: int

    index = pd.MultiIndex.from_arrays([pd.DatetimeIndex([_NOON]), pd.DatetimeIndex([_DAY])])
    with pytest.raises(ValidationError, match="Index level 0.*allowed values"):
        DataFrame[Schema](pd.DataFrame({"x": [1]}, index=index))


def test_in_validator_reads_datetimes_as_dates_on_a_union_with_date() -> None:
    """The date values of a union column follow the date rule; its other values are kept"""

    class Schema(Protocol):
        v: Annotated[date | str, In([_NOON, datetime(2024, 1, 2), "a"])]

    DataFrame[Schema](pd.DataFrame({"v": pd.Series([date(2024, 1, 2), "a"], dtype=object)}))
    with pytest.raises(ValidationError, match="v.*allowed values"):
        DataFrame[Schema](pd.DataFrame({"v": pd.Series([_NOON, "a"], dtype=object)}))


@pytest.mark.parametrize("other", [datetime, Any])
def test_in_validator_keeps_matching_datetimes_on_a_union_with_datetime(other: Any) -> None:
    class Schema(Protocol):
        v: Annotated[date | other, In([_NOON])]  # type: ignore[valid-type]

    DataFrame[Schema](pd.DataFrame({"v": pd.Series([_NOON], dtype=object)}))


def test_in_validator_keeps_matching_datetimes_on_a_datetime_column() -> None:
    """A datetime column is not a date column: a datetime at another time matches there"""

    class Schema(Protocol):
        v: Annotated[datetime, In([_NOON])]
        w: Annotated[datetime, In([_AWARE_NOON])]

    DataFrame[Schema](
        pd.DataFrame(
            {
                "v": _date_column_at_times("datetime64", _NOON),
                "w": _date_column_at_times("datetime64", _AWARE_NOON),
            }
        )
    )


def test_regex_validator_accepts_matching_values():
    """Regex validator accepts values that match the pattern"""
    df = pd.DataFrame({"email": ["user@example.com", "test@test.org", "admin@company.co.jp"]})
    result = DataFrame[EmailSchema](df)
    assert isinstance(result, pd.DataFrame)


def test_regex_validator_rejects_non_matching_values():
    """Regex validator rejects values that don't match the pattern"""
    df = pd.DataFrame({"email": ["user@example.com", "invalid-email", "test@test.org"]})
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

    df = pd.DataFrame({"v": [value]})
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

    df = pd.DataFrame({"v": [value]})
    DataFrame[Schema](df)


def test_regex_validator_ignores_null_in_optional_column():
    """Regex validator skips nulls in Optional columns like the comparison validators do"""

    class Schema(Protocol):
        v: Annotated[str | None, Regex(r"[a-z]+")]

    df = pd.DataFrame({"v": ["abc", None]})
    DataFrame[Schema](df)


def test_minlen_validator_accepts_valid_length():
    """MinLen validator accepts strings with sufficient length"""
    df = pd.DataFrame({"username": ["alice", "bob123", "charlie"]})
    result = DataFrame[UsernameMinLenSchema](df)
    assert isinstance(result, pd.DataFrame)


def test_minlen_validator_rejects_short_strings():
    """MinLen validator rejects strings that are too short"""
    df = pd.DataFrame({"username": ["alice", "ab", "charlie"]})
    with pytest.raises(ValidationError, match="username.*length"):
        DataFrame[UsernameMinLenSchema](df)


def test_maxlen_validator_accepts_valid_length():
    """MaxLen validator accepts strings within length limit"""
    df = pd.DataFrame({"username": ["alice", "bob", "verylongusername123"]})
    result = DataFrame[UsernameMaxLenSchema](df)
    assert isinstance(result, pd.DataFrame)


def test_maxlen_validator_rejects_long_strings():
    """MaxLen validator rejects strings that are too long"""
    df = pd.DataFrame({"username": ["alice", "thisusernameiswaytoolongtobevalid", "bob"]})
    with pytest.raises(ValidationError, match="username.*length"):
        DataFrame[UsernameMaxLenSchema](df)


def is_positive(value: Any) -> bool:
    """Custom validator function for testing."""
    return value > 0


class CustomValidatorSchema(Protocol):
    value: Annotated[int, Custom(is_positive, "must be positive")]


def test_custom_validator_accepts_valid_values():
    """Custom validator accepts values that pass the validation function"""
    df = pd.DataFrame({"value": [1, 2, 3, 100]})
    result = DataFrame[CustomValidatorSchema](df)
    assert isinstance(result, pd.DataFrame)


def test_custom_validator_rejects_invalid_values():
    """Custom validator rejects values that fail the validation function"""
    df = pd.DataFrame({"value": [1, -5, 3]})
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
    "kind, values, dtype",
    [
        (int, [1, None, 3], "Int64"),
        (float, [1.5, np.nan, 3.5], "float64"),
        (float, [1.5, None, 3.5], "Float64"),
        (str, ["a", None, "c"], "string"),
        (str, ["a", None, np.nan, pd.NA, "c"], "object"),
        (datetime, [datetime(2024, 1, 1), None], "datetime64[ns]"),
    ],
)
def test_custom_is_not_called_on_nulls_in_an_optional_column(
    kind: type, values: list[Any], dtype: str
):
    recorder = Recorder()

    class Schema(Protocol):
        x: Annotated[kind | None, Custom(recorder, "rejected")]  # type: ignore[valid-type]

    DataFrame[Schema](pd.DataFrame({"x": pd.Series(values, dtype=dtype)}))

    assert len(recorder.seen) == len([v for v in values if not pd.isna(v)])
    assert not any(pd.isna(v) for v in recorder.seen)


def test_custom_rejects_a_value_next_to_nulls_and_reports_its_row():
    def is_positive_str(value: Any) -> bool:
        return value.startswith("+")

    class Schema(Protocol):
        s: Annotated[str | None, Custom(is_positive_str, "must start with +")]

    df = pd.DataFrame({"s": ["+1", None, "-2", None]}, index=pd.Index(["a", "b", "c", "d"]))

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema](df)
    assert str(exc_info.value) == (
        "Column 's': must start with +\n\n"
        "Sample invalid values (showing first 1 of 1):\n  Row c: '-2'"
    )


@pytest.mark.parametrize(
    "series",
    [
        pd.Series([], dtype="Float64"),
        pd.Series([None, None], dtype="Float64"),
        pd.Series([None, None], dtype="object"),
        pd.Series([np.nan, np.nan], dtype="float64"),
    ],
)
def test_custom_passes_an_empty_or_all_null_optional_column(series: pd.Series):
    def never(value: Any) -> bool:
        return False

    class Schema(Protocol):
        x: Annotated[float | None, Custom(never, "never valid")]

    DataFrame[Schema](pd.DataFrame({"x": series}))


@pytest.mark.parametrize("values", [[2**53 + 1], [2**53 + 1, None], [None, 2**53 + 1]])
def test_custom_gets_python_ints_from_an_int64_column_with_or_without_nulls(
    values: list[Any],
):
    recorder = Recorder()

    class Schema(Protocol):
        x: Annotated[int | None, Custom(recorder, "rejected")]

    DataFrame[Schema](pd.DataFrame({"x": pd.array(values, dtype="Int64")}))

    assert recorder.seen == [2**53 + 1]
    assert [type(v) for v in recorder.seen] == [int]


@pytest.mark.parametrize(
    "values, dtype, expected",
    [
        ([2**64 - 1, None], "UInt64", int),
        ([2**63 - 1], "int64", int),
        ([1.5, None], "Float64", float),
        ([1.5, np.nan], "float64", float),
        ([True, None], "boolean", bool),
        (["a", None], "string", str),
    ],
)
def test_custom_gets_python_values_of_the_column_dtype(
    values: list[Any], dtype: str, expected: type
):
    recorder = Recorder()

    class Schema(Protocol):
        x: Annotated[expected | None, Custom(recorder, "rejected")]  # type: ignore[valid-type]

    DataFrame[Schema](pd.DataFrame({"x": pd.Series(values, dtype=dtype)}))

    assert [type(v) for v in recorder.seen] == [expected]
    assert recorder.seen == [values[0]]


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
    df = pd.DataFrame({"score": values})
    result = DataFrame[schema](df)
    assert isinstance(result, pd.DataFrame)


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
    df = pd.DataFrame({"score": values})
    with pytest.raises(ValidationError, match=expected_message):
        DataFrame[schema](df)


def test_comparison_validator_ignores_null_in_optional_column():
    """Comparison validators skip nulls in Optional columns like Range does"""
    df = pd.DataFrame({"score": [1.5, None, 0.0]})
    result = DataFrame[OptionalGeSchema](df)
    assert isinstance(result, pd.DataFrame)


class OptionalOutsideAnnotatedSchema(Protocol):
    score: Annotated[int, Range(0, 10)] | None


def test_validator_applies_when_optional_wraps_annotated():
    """Annotated[T, ...] | None means the same as Annotated[T | None, ...]"""
    df = pd.DataFrame({"score": pd.array([1, None, 20], dtype="Int64")})
    with pytest.raises(ValidationError, match="score.*range"):
        DataFrame[OptionalOutsideAnnotatedSchema](df)


def test_optional_wrapping_annotated_accepts_nulls():
    """The None outside Annotated makes the column nullable"""
    df = pd.DataFrame({"score": pd.array([1, None, 10], dtype="Int64")})
    result = DataFrame[OptionalOutsideAnnotatedSchema](df)
    assert isinstance(result, pd.DataFrame)


class StrictGe(Ge):
    pass


class SubclassGeSchema(Protocol):
    score: Annotated[int, StrictGe(0)]


def test_comparison_validator_subclass_is_applied():
    """Subclasses of comparison validators are dispatched like the base class"""
    df = pd.DataFrame({"score": [1, -1]})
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

    df = pd.DataFrame({"v": ["a", "b"]})
    with pytest.raises(
        ValidationError, match=f"v.*{expected_name} requires a numeric or temporal column"
    ):
        DataFrame[Schema](df)


def test_numeric_validator_rejects_bool_column() -> None:
    """bool is not treated as numeric, so both backends reject it the same way"""

    class Schema(Protocol):
        v: Annotated[bool, Ge(0)]

    df = pd.DataFrame({"v": [True, False]})
    with pytest.raises(ValidationError, match="v.*Ge requires a numeric or temporal column"):
        DataFrame[Schema](df)


def test_numeric_validator_error_sets_column_name() -> None:
    """The dtype rejection is attributed to the column like other validation errors"""

    class Schema(Protocol):
        v: Annotated[str, Ge(0)]

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema](pd.DataFrame({"v": ["a"]}))
    assert exc_info.value.column_name == "v"


def test_bound_validator_accepts_datetime_column() -> None:
    """Datetime columns are orderable, so datetime bounds keep working"""

    class Schema(Protocol):
        v: Annotated[datetime, Ge(datetime(2020, 1, 1))]

    DataFrame[Schema](pd.DataFrame({"v": [datetime(2021, 1, 1)]}))
    with pytest.raises(ValidationError, match="v.*>= 2020-01-01"):
        DataFrame[Schema](pd.DataFrame({"v": [datetime(2019, 1, 1)]}))


DATE_BOUND_CASES = [
    pytest.param(
        Range(date(2020, 1, 1), date(2020, 12, 31)), date(2020, 6, 1), date(2021, 1, 1), id="Range"
    ),
    pytest.param(Ge(date(2020, 1, 1)), date(2020, 1, 1), date(2019, 12, 31), id="Ge"),
    pytest.param(Gt(date(2020, 1, 1)), date(2020, 1, 2), date(2020, 1, 1), id="Gt"),
    pytest.param(Le(date(2020, 1, 1)), date(2020, 1, 1), date(2020, 1, 2), id="Le"),
    pytest.param(Lt(date(2020, 1, 1)), date(2019, 12, 31), date(2020, 1, 1), id="Lt"),
]


@pytest.mark.parametrize("validator, valid, invalid", DATE_BOUND_CASES)
@pytest.mark.parametrize(
    "to_series",
    [
        pytest.param(lambda d: pd.Series([d], dtype=object), id="object"),
        # date columns are coerced to datetime64[ns], so a date bound must compare with Timestamps
        pytest.param(lambda d: pd.Series(pd.to_datetime([d])), id="datetime64"),
    ],
)
def test_bound_validator_accepts_date_bound_on_date_column(
    validator: Any, valid: date, invalid: date, to_series: Callable[[date], pd.Series]
) -> None:
    """date bounds apply to date columns whichever storage pandas uses for them"""

    class Schema(Protocol):
        v: Annotated[date, validator]

    DataFrame[Schema](pd.DataFrame({"v": to_series(valid)}))
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema](pd.DataFrame({"v": to_series(invalid)}))
    assert exc_info.value.column_name == "v"


def test_incomparable_date_bound_reports_the_bound_as_written() -> None:
    """The error names the user's date, not the Timestamp it was converted to"""

    class Schema(Protocol):
        v: Annotated[datetime, Ge(date(2020, 1, 1))]

    df = pd.DataFrame({"v": pd.to_datetime(["2021-01-01"]).tz_localize("UTC")})
    with pytest.raises(ValidationError, match=r"datetime\.date\(2020, 1, 1\) cannot be compared"):
        DataFrame[Schema](df)


def test_range_accepts_datetime_bounds() -> None:
    """Range takes datetime bounds the same way as the one-sided validators"""

    class Schema(Protocol):
        v: Annotated[datetime, Range(datetime(2020, 1, 1), datetime(2020, 12, 31))]

    DataFrame[Schema](pd.DataFrame({"v": [datetime(2020, 6, 1)]}))
    with pytest.raises(ValidationError, match="v.*in range \\[2020-01-01 00:00:00, 2020-12-31"):
        DataFrame[Schema](pd.DataFrame({"v": [datetime(2021, 1, 1)]}))


def test_bound_validator_accepts_decimal_bounds() -> None:
    """Decimal bounds compare exactly against Decimal values"""

    class Schema(Protocol):
        v: Annotated[Any, Range(Decimal("0.1"), Decimal("0.3"))]

    DataFrame[Schema](pd.DataFrame({"v": [Decimal("0.1"), Decimal("0.3")]}))
    with pytest.raises(ValidationError, match="v.*in range \\[0.1, 0.3\\]"):
        DataFrame[Schema](pd.DataFrame({"v": [Decimal("0.30001")]}))


def test_bound_validator_accepts_timedelta_bound() -> None:
    """timedelta bounds apply to timedelta columns"""

    class Schema(Protocol):
        v: Annotated[timedelta, Lt(timedelta(hours=1))]

    DataFrame[Schema](pd.DataFrame({"v": [timedelta(minutes=59)]}))
    with pytest.raises(ValidationError, match="v.*< 1:00:00"):
        DataFrame[Schema](pd.DataFrame({"v": [timedelta(hours=1)]}))


def test_bound_validator_accepts_time_bound() -> None:
    """time bounds apply to time-of-day values"""

    class Schema(Protocol):
        v: Annotated[Any, Lt(time(12))]

    DataFrame[Schema](pd.DataFrame({"v": [time(11, 59)]}))
    with pytest.raises(ValidationError, match="v.*< 12:00:00"):
        DataFrame[Schema](pd.DataFrame({"v": [time(12)]}))


def test_bound_validator_accepts_object_decimal_column() -> None:
    """Decimal values live in object dtype in pandas but are numeric, matching polars Decimal"""

    class Schema(Protocol):
        v: Annotated[Any, Ge(0)]

    DataFrame[Schema](pd.DataFrame({"v": [Decimal("1.5")]}))
    with pytest.raises(ValidationError, match="v.*>= 0"):
        DataFrame[Schema](pd.DataFrame({"v": [Decimal("-1.5")]}))


ARROW_TEMPORAL_BOUND_CASES = [
    pytest.param("date32", Ge(date(2020, 1, 1)), date(2020, 1, 1), date(2019, 12, 31), id="date32"),
    pytest.param("date64", Lt(date(2020, 1, 1)), date(2019, 12, 31), date(2020, 1, 1), id="date64"),
    pytest.param(
        "timestamp",
        Range(datetime(2020, 1, 1), datetime(2020, 12, 31)),
        datetime(2020, 6, 1),
        datetime(2021, 1, 1),
        id="timestamp",
    ),
    pytest.param(
        "timestamp",
        Ge(date(2020, 1, 1)),
        datetime(2020, 1, 1),
        datetime(2019, 12, 31, 23),
        id="timestamp-date-bound",
    ),
    pytest.param("time64", Le(time(12)), time(12), time(12, 1), id="time64"),
    pytest.param("duration", Gt(timedelta(0)), timedelta(seconds=1), timedelta(0), id="duration"),
]


@pytest.mark.parametrize("arrow_type, validator, valid, invalid", ARROW_TEMPORAL_BOUND_CASES)
def test_bound_validator_accepts_pyarrow_temporal_column(
    arrow_type: str, validator: Any, valid: Any, invalid: Any
) -> None:
    """pyarrow-backed temporal columns are orderable, matching polars temporal dtypes"""
    pa = pytest.importorskip("pyarrow")
    if not hasattr(pd, "ArrowDtype"):
        pytest.skip("pd.ArrowDtype requires pandas 1.5+")
    dtype = pd.ArrowDtype(
        {
            "date32": pa.date32(),
            "date64": pa.date64(),
            "timestamp": pa.timestamp("us"),
            "time64": pa.time64("us"),
            "duration": pa.duration("us"),
        }[arrow_type]
    )

    class Schema(Protocol):
        v: Annotated[Any | None, validator]

    DataFrame[Schema](pd.DataFrame({"v": pd.array([valid, None], dtype=dtype)}))
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema](pd.DataFrame({"v": pd.array([invalid], dtype=dtype)}))
    assert exc_info.value.column_name == "v"
    assert "requires a numeric or temporal column" not in str(exc_info.value)


def test_incomparable_bound_on_pyarrow_timestamp_column() -> None:
    """A tz-aware bound on a naive pyarrow timestamp column is a ValidationError, not TypeError"""
    pa = pytest.importorskip("pyarrow")
    if not hasattr(pd, "ArrowDtype"):
        pytest.skip("pd.ArrowDtype requires pandas 1.5+")

    class Schema(Protocol):
        v: Annotated[Any, Ge(datetime(2020, 1, 1, tzinfo=UTC))]

    df = pd.DataFrame(
        {"v": pd.array([datetime(2021, 1, 1)], dtype=pd.ArrowDtype(pa.timestamp("us")))}
    )
    with pytest.raises(ValidationError, match="v.*Ge bound .* cannot be compared"):
        DataFrame[Schema](df)


def test_bound_validator_rejects_pyarrow_non_temporal_column() -> None:
    """Only temporal pyarrow types are let through; strings are still rejected"""
    pa = pytest.importorskip("pyarrow")
    if not hasattr(pd, "ArrowDtype"):
        pytest.skip("pd.ArrowDtype requires pandas 1.5+")

    class Schema(Protocol):
        v: Annotated[Any, Ge(0)]

    df = pd.DataFrame({"v": pd.array(["a"], dtype=pd.ArrowDtype(pa.string()))})
    with pytest.raises(ValidationError, match="v.*Ge requires a numeric or temporal column"):
        DataFrame[Schema](df)


@pytest.mark.parametrize(
    "dtype",
    ["uint8", "UInt8", "int64", "Int64", "uint8[pyarrow]", "int64[pyarrow]", "uint64[pyarrow]"],
)
def test_bound_outside_integer_dtype(dtype: str) -> None:
    """A bound the dtype cannot hold is always met or always violated, not an OverflowError"""
    if dtype.endswith("[pyarrow]"):
        pytest.importorskip("pyarrow")

    class Within(Protocol):
        v: Annotated[int | None, Range(-1, 2**70)]

    class Above(Protocol):
        v: Annotated[int | None, Ge(2**70)]

    df = pd.DataFrame({"v": pd.array([1, 2], dtype=dtype)})
    DataFrame[Within](df)
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Above](df)
    assert exc_info.value.column_name == "v"


@pytest.mark.parametrize(
    "dtype, validator, values, invalid",
    [
        pytest.param("uint64[pyarrow]", Le(2**63), [1, None, 2**64 - 1], [(2, 2**64 - 1)]),
        pytest.param("uint64[pyarrow]", Ge(2**64 - 1), [2**64 - 1], None),
        pytest.param("double[pyarrow]", Range(-(2**70), 2**70), [1.5, None, 1e30], [(2, 1e30)]),
        pytest.param("float[pyarrow]", Lt(-(2**70)), [-1e30], None),
    ],
)
def test_pyarrow_bound_outside_int64(
    dtype: str, validator: Any, values: list[Any], invalid: list[Any] | None
) -> None:
    """pyarrow takes an integer bound as int64, yet the column may hold values beyond it"""
    pytest.importorskip("pyarrow")

    class Schema(Protocol):
        v: Annotated[Any | None, validator]

    df = pd.DataFrame({"v": pd.array(values, dtype=dtype)})
    if invalid is None:
        DataFrame[Schema](df)
        return
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema](df)
    assert exc_info.value.invalid_samples == invalid


def test_bound_validator_rejects_incomparable_bound() -> None:
    """A bound of the wrong kind raises ValidationError instead of a bare TypeError"""

    class Schema(Protocol):
        v: Annotated[datetime, Ge(0)]

    with pytest.raises(ValidationError, match="v.*Ge bound 0 cannot be compared"):
        DataFrame[Schema](pd.DataFrame({"v": [datetime(2021, 1, 1)]}))


STRING_DTYPES = [
    pytest.param("object", id="object"),
    pytest.param("string[python]", id="string-python"),
    pytest.param("string[pyarrow]", id="string-pyarrow"),
    pytest.param("large_string[pyarrow]", id="arrow-dtype"),
]


def _string_series(values: list[str | None], dtype: str) -> pd.Series:
    if "pyarrow" in dtype:
        pytest.importorskip("pyarrow")
    return pd.Series(values, dtype=dtype)


@pytest.mark.parametrize("dtype", STRING_DTYPES)
@pytest.mark.parametrize(
    ("pattern", "value"),
    [
        (r"[a-z]+", "abc123"),
        (r"a|b", "ab"),
        (r"^a|b$", "ab"),
        (r"(?m)abc", "x\nabc"),
    ],
)
def test_regex_validator_rejects_partial_match_for_every_string_dtype(
    pattern: str, value: str, dtype: str
):
    """Full-match semantics must not depend on how the string column is stored"""

    class Schema(Protocol):
        v: Annotated[str, Regex(pattern)]

    df = pd.DataFrame({"v": _string_series([value], dtype)})
    with pytest.raises(ValidationError, match="v.*pattern"):
        DataFrame[Schema](df)


@pytest.mark.parametrize("dtype", [*STRING_DTYPES, pytest.param("str", id="str")])
@pytest.mark.parametrize(
    ("pattern", "values", "passes"),
    [
        pytest.param(r"(ab)+", ["abab", "ab"], True, id="group"),
        pytest.param(r"(ab)+", ["abab", "aba"], False, id="group-partial"),
        pytest.param(r"(?P<word>[a-z]+)-(\d+)", ["abc-1"], True, id="named-groups"),
        pytest.param(r"(?P<word>[a-z]+)-(\d+)", ["abc-"], False, id="named-groups-partial"),
    ],
)
def test_regex_validator_with_groups_does_not_warn_on_any_string_dtype(
    pattern: str, values: list[str], passes: bool, dtype: str
):
    """
    pandas warns that a pattern has match groups when str.contains runs it, which pavise only
    matches: https://github.com/kitagry/pavise/issues/177
    """

    class Schema(Protocol):
        v: Annotated[str | None, Regex(pattern)]

    # "str" is pandas' default string dtype, pyarrow-backed on pandas 3
    df = pd.DataFrame({"v": _string_series([*values, None], dtype)})
    with warnings.catch_warnings():
        # Only the match-groups warning: unrelated library deprecations must not fail this test
        warnings.filterwarnings("error", message=".*match groups")
        if passes:
            DataFrame[Schema](df)
        else:
            with pytest.raises(ValidationError, match="v.*pattern"):
                DataFrame[Schema](df)


@pytest.mark.parametrize("dtype", STRING_DTYPES)
@pytest.mark.parametrize(
    ("pattern", "value"),
    [
        (r"[a-z]+", "abc"),
        (r"^a|b$", "b"),
        (r"(?i)abc", "ABC"),
    ],
)
def test_regex_validator_accepts_full_match_for_every_string_dtype(
    pattern: str, value: str, dtype: str
):
    """Full matches, including leading inline flags, pass on every string dtype"""

    class Schema(Protocol):
        v: Annotated[str, Regex(pattern)]

    df = pd.DataFrame({"v": _string_series([value], dtype)})
    DataFrame[Schema](df)


@pytest.mark.parametrize("dtype", STRING_DTYPES)
def test_regex_validator_reports_invalid_pattern_as_validation_error(dtype: str):
    """A pattern the engine cannot compile raises ValidationError, not a raw backend error"""

    class Schema(Protocol):
        v: Annotated[str, Regex("(")]

    df = pd.DataFrame({"v": _string_series(["abc"], dtype)})
    with pytest.raises(ValidationError, match=r"v.*invalid regex pattern '\('") as exc_info:
        DataFrame[Schema](df)
    assert exc_info.value.column_name == "v"


@pytest.mark.parametrize("dtype", STRING_DTYPES)
def test_regex_validator_rejects_syntax_python_re_lacks_on_every_string_dtype(dtype: str):
    """Pyarrow-backed columns also check the pattern with Python's re, as the docs promise"""

    class Schema(Protocol):
        v: Annotated[str, Regex(r"\pL+")]

    df = pd.DataFrame({"v": _string_series(["ab"], dtype)})
    with pytest.raises(ValidationError, match=r"v.*invalid regex pattern"):
        DataFrame[Schema](df)


@pytest.mark.parametrize(
    "dtype",
    [d for d in STRING_DTYPES if "pyarrow" in str(d.values[0])],
)
def test_regex_validator_reports_re2_unsupported_syntax_as_validation_error(dtype: str):
    """RE2 has no verbose mode; pyarrow's ArrowInvalid surfaces as ValidationError"""

    class Schema(Protocol):
        v: Annotated[str, Regex(r"(?x)a")]

    df = pd.DataFrame({"v": _string_series(["a"], dtype)})
    with pytest.raises(ValidationError, match=r"v.*invalid regex pattern"):
        DataFrame[Schema](df)


@pytest.mark.parametrize("dtype", STRING_DTYPES)
def test_regex_validator_rejects_pattern_that_only_compiles_once_wrapped(dtype: str):
    """`a)|(b` is invalid, but wrapped as `^(?:a)|(b)$` it would compile and match prefixes"""

    class Schema(Protocol):
        v: Annotated[str, Regex("a)|(b")]

    df = pd.DataFrame({"v": _string_series(["axyz"], dtype)})
    with pytest.raises(ValidationError, match=r"v.*invalid regex pattern"):
        DataFrame[Schema](df)


@pytest.mark.parametrize(
    "dtype",
    [d for d in STRING_DTYPES if "pyarrow" in str(d.values[0])],
)
def test_regex_validator_reports_re2_unsupported_syntax_on_empty_column(dtype: str):
    """The pattern error must not depend on whether the column has data yet"""

    # pandas 3 falls back to Python re for some RE2-unsupported syntax (e.g. lookbehind),
    # but not for verbose mode, so (?x) fails on every supported pandas version
    class Schema(Protocol):
        v: Annotated[str, Regex(r"(?x)a")]

    df = pd.DataFrame({"v": _string_series([], dtype)})
    with pytest.raises(ValidationError, match=r"v.*invalid regex pattern"):
        DataFrame[Schema](df)


# RE2, used for pyarrow-backed columns, has no verbose mode at all
@pytest.mark.parametrize("dtype", ["object", "string[python]"])
def test_regex_validator_accepts_verbose_pattern_ending_in_comment(dtype: str):
    """Verbose patterns ending in a comment behave as on polars (these paths use re.fullmatch)"""

    class Schema(Protocol):
        v: Annotated[str, Regex(r"(?x)[a-z]+  # letters")]

    DataFrame[Schema](pd.DataFrame({"v": _string_series(["abc"], dtype)}))
    with pytest.raises(ValidationError, match="v.*pattern"):
        DataFrame[Schema](pd.DataFrame({"v": _string_series(["abc1"], dtype)}))


class UsernameLengthSchema(Protocol):
    username: Annotated[str, MinLen(3), MaxLen(5)]


def test_minlen_and_maxlen_report_minlen_first_when_both_fail():
    """MinLen is reported before MaxLen when a column breaks both"""
    df = pd.DataFrame({"username": ["ab", "toolongname"]})
    with pytest.raises(ValidationError, match="shorter than minimum length"):
        DataFrame[UsernameLengthSchema](df)


def test_minlen_and_maxlen_report_maxlen_when_only_it_fails():
    """MaxLen is reported when the strings are long enough but some are too long"""
    df = pd.DataFrame({"username": ["abc", "toolongname"]})
    with pytest.raises(ValidationError, match="longer than maximum length"):
        DataFrame[UsernameLengthSchema](df)


def test_minlen_and_maxlen_compute_string_lengths_once(monkeypatch: pytest.MonkeyPatch):
    """MinLen and MaxLen on one column share the string lengths instead of computing them twice"""
    # Taken from an instance so the test does not depend on pandas' private module layout
    string_methods = type(pd.Series(["a"]).str)

    calls = 0
    original_len = string_methods.len

    def counting_len(self: Any) -> Any:
        nonlocal calls
        calls += 1
        return original_len(self)

    monkeypatch.setattr(string_methods, "len", counting_len)
    df = pd.DataFrame({"username": ["abc", "abcde"]})
    DataFrame[UsernameLengthSchema](df)
    assert calls == 1


def test_unique_validator_reports_every_row_of_repeated_nulls():
    """Unique treats nulls as equal and reports every row that holds one"""

    class Schema(Protocol):
        v: Annotated[int | None, Unique()]

    df = pd.DataFrame({"v": pd.array([1, None, 2, None], dtype="Int64")})
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Schema](df)
    assert str(exc_info.value) == (
        "Column 'v': contains duplicate values\n\n"
        "Sample invalid values (showing first 2 of 2):\n"
        "  Row 1: <NA>\n"
        "  Row 3: <NA>"
    )


# Bounds on float columns are rounded to the column's precision before comparing, as polars
# does, whatever the numpy, pandas or pyarrow version and the bound's type:
# https://github.com/kitagry/pavise/issues/163
FLOAT32_MAX = float(np.finfo(np.float32).max)
FLOAT32_TENTH = float(np.float32(0.1))  # 0.10000000149..., above 0.1
# Halfway between the largest float32 and the next power of two, so it rounds to infinity
HALFWAY_TO_INFINITY = 3.4028235677973366e38
# Below the largest float32, where numpy < 2 used to compare a Python float unrounded
NEAR_FLOAT32_MAX = 3.4024096038173265e38
NEAR_FLOAT32_MAX_ROUNDED = float(np.float32(NEAR_FLOAT32_MAX))  # below NEAR_FLOAT32_MAX

FLOAT_BOUND_CASES = [
    # (bound, value, whether the value passes once the bound is rounded)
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
    pytest.param(Ge(2**128 - 2**103), FLOAT32_MAX, False, id="int-to-infinity"),
    pytest.param(Le(10**400), math.inf, True, id="int-beyond-float64"),
    pytest.param(Ge(-(10**400)), -math.inf, True, id="negative-int-beyond-float64"),
]


def _float32_columns() -> dict[str, Callable[[float], Any]]:
    import pyarrow as pa

    return {
        "numpy": lambda v: np.array([v], dtype=np.float32),
        "masked": lambda v: pd.array([v], dtype="Float32"),
        "pyarrow": lambda v: pd.array([v], dtype=pd.ArrowDtype(pa.float32())),
    }


def _check_bound(column: Any, bound: Any, passes: bool) -> None:
    class Schema(Protocol):
        value: Annotated[float, bound]

    df = pd.DataFrame({"value": column})
    # numpy >= 2 warns of an overflow when it casts a bound beyond the column's range itself
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        if passes:
            DataFrame[Schema](df)
        else:
            with pytest.raises(ValidationError, match="value"):
                DataFrame[Schema](df)


@pytest.mark.parametrize("storage", ["numpy", "masked", "pyarrow"])
@pytest.mark.parametrize(("bound", "value", "passes"), FLOAT_BOUND_CASES)
def test_bounds_on_single_precision_columns_are_rounded_to_single_precision(
    storage: str, bound: Any, value: float, passes: bool
) -> None:
    with np.errstate(over="ignore"):
        column = _float32_columns()[storage](value)

    _check_bound(column, bound, passes)


@pytest.mark.parametrize(
    ("bound", "value", "passes"),
    [
        # 2049 lies halfway between the half-precision values 2048 and 2050, and rounds to even
        pytest.param(Ge(2049), 2048.0, True, id="int"),
        pytest.param(Gt(2049), 2048.0, False, id="strict-int"),
        # Beyond the largest half-precision value 65504
        pytest.param(Le(70000.0), math.inf, True, id="to-infinity"),
        pytest.param(Ge(70000.0), 65504.0, False, id="to-infinity-excludes-max"),
    ],
)
def test_bounds_on_half_precision_columns_are_rounded_to_half_precision(
    bound: Any, value: float, passes: bool
) -> None:
    _check_bound(np.array([value], dtype=np.float16), bound, passes)


@pytest.mark.parametrize("storage", ["numpy", "masked", "pyarrow"])
@pytest.mark.parametrize(
    ("bound", "value", "passes"),
    [
        # 0.1 is the double nearest to Decimal("0.1"), and lies above it
        pytest.param(Le(Decimal("0.1")), 0.1, True, id="decimal"),
        pytest.param(Lt(Decimal("0.1")), 0.1, False, id="strict-decimal"),
        pytest.param(Le(Fraction(1, 10)), 0.1, True, id="fraction"),  # pyright: ignore[reportArgumentType]
        pytest.param(Le(10**400), math.inf, True, id="int-beyond-float64"),
        pytest.param(Gt(10**400), 1.7976931348623157e308, False, id="strict-int-beyond-float64"),
    ],
)
def test_bounds_on_double_precision_columns_are_rounded_to_double_precision(
    storage: str, bound: Any, value: float, passes: bool
) -> None:
    import pyarrow as pa

    dtype = {"numpy": "float64", "masked": "Float64", "pyarrow": pd.ArrowDtype(pa.float64())}
    _check_bound(pd.array([value], dtype=dtype[storage]), bound, passes)


def test_float_bound_messages_show_the_bound_as_written() -> None:
    class Schema(Protocol):
        value: Annotated[pd.Float32Dtype, Lt(Decimal("0.1"))]

    with pytest.raises(ValidationError, match=r"values must be < 0\.1\n"):
        DataFrame[Schema](pd.DataFrame({"value": pd.array([FLOAT32_TENTH], dtype="Float32")}))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "bound",
    [
        # Bound does not name numpy timedelta64, which reaches pavise at runtime
        pytest.param(Le(np.timedelta64(10, "ns")), id="timedelta64"),  # pyright: ignore[reportArgumentType]
    ],
)
def test_float_columns_reject_bounds_that_are_not_numbers(dtype: str, bound: Any) -> None:
    class Schema(Protocol):
        value: Annotated[float, bound]

    with pytest.raises(ValidationError, match="cannot be compared"):
        DataFrame[Schema](pd.DataFrame({"value": np.array([5.0], dtype=dtype)}))


class DayAfterNoon(Protocol):
    day: Annotated[date, Gt(datetime(2020, 1, 1, 12))]


class DayInNumpyRange(Protocol):
    day: Annotated[
        date,
        Range(np.datetime64("2020-01-01T12:00"), np.datetime64("2020-01-31")),  # pyright: ignore[reportArgumentType]
    ]


class OptionalDayAfterNoon(Protocol):
    day: Annotated[date | None, Gt(datetime(2020, 1, 1, 12))]


@pytest.mark.parametrize("schema", [DayAfterNoon, DayInNumpyRange])
def test_instant_bounds_compare_with_date_objects_as_midnights(schema: type):
    """As they do with a datetime64 column: date objects are the dtype of a date column"""
    DataFrame[schema](pd.DataFrame({"day": [date(2020, 1, 2)]}, dtype=object))
    with pytest.raises(ValidationError, match=r"Column 'day'[\s\S]*Row 0: 2020-01-01$"):
        DataFrame[schema](pd.DataFrame({"day": [date(2020, 1, 1), date(2020, 1, 2)]}, dtype=object))


def test_instant_bounds_skip_null_date_objects():
    DataFrame[OptionalDayAfterNoon](pd.DataFrame({"day": [date(2020, 1, 2), None]}, dtype=object))


def test_aware_bound_cannot_be_compared_with_date_objects():
    class Schema(Protocol):
        day: Annotated[date, Gt(datetime(2020, 1, 1, tzinfo=UTC))]

    with pytest.raises(ValidationError, match="cannot be compared"):
        DataFrame[Schema](pd.DataFrame({"day": [date(2020, 1, 2)]}, dtype=object))


@pytest.mark.parametrize("values", [[], [None, None]])
def test_bounds_accept_a_date_column_without_values(values: list[None]):
    """make_empty() gives a date column object dtype, which holds no value to infer from"""
    DataFrame[OptionalDayAfterNoon](pd.DataFrame({"day": pd.Series(values, dtype=object)}))
    DataFrame[DayInNumpyRange](DataFrame[DayInNumpyRange].make_empty())


class DayAfterNanosecondEpoch(Protocol):
    day: Annotated[date, Gt(np.datetime64("2020-01-01T00:00:00.000000000"))]  # pyright: ignore[reportArgumentType]


def test_instant_bounds_compare_with_date_objects_beyond_the_nanosecond_range():
    """Dates beyond 1678-2262 would overflow if converted to the bound's nanoseconds"""
    DataFrame[DayAfterNanosecondEpoch](pd.DataFrame({"day": [date(3000, 1, 1)]}, dtype=object))
    with pytest.raises(ValidationError, match=r"Row 0: 1000-01-01$"):
        DataFrame[DayAfterNanosecondEpoch](pd.DataFrame({"day": [date(1000, 1, 1)]}, dtype=object))


def test_timestamp_bounds_keep_their_nanoseconds_against_date_objects():
    class Schema(Protocol):
        day: Annotated[date, Lt(pd.Timestamp("2020-01-01 00:00:00.000000001"))]  # pyright: ignore[reportArgumentType]

    DataFrame[Schema](pd.DataFrame({"day": [date(2020, 1, 1)]}, dtype=object))
    with pytest.raises(ValidationError, match=r"Row 0: 2020-01-02$"):
        DataFrame[Schema](pd.DataFrame({"day": [date(2020, 1, 2)]}, dtype=object))
