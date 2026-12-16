"""Generating DataFrames that match a schema, for property-based tests."""

from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal, Protocol, cast

import numpy as np
import pandas as pd
import polars as pl
import polars.testing as pl_testing
import pytest
from hypothesis import find, given, settings
from hypothesis.errors import InvalidArgument, NoSuchExample

from pavise._strategies.strategy import Backend, dataframes, generate
from pavise.pandas import DataFrame as PandasDataFrame
from pavise.polars import DataFrame as PolarsDataFrame
from pavise.validators import Ge, Gt, In, Le, Lt, MaxLen, MinLen, Range, Unique

from ._examples import first_example

BACKENDS: list[Backend] = ["pandas", "polars"]
DATAFRAME_CLASSES = {"pandas": PandasDataFrame, "polars": PolarsDataFrame}


class UserSchema(Protocol):
    id: Annotated[int, Unique()]
    user_id: Annotated[int, Range(1, 1_000_000)]
    name: Annotated[str, MaxLen(20)]
    note: str | None
    score: Annotated[float, Range(0, 1)]
    price: Annotated[float | None, Ge(0)]
    age: Annotated[int | None, Range(0, 150)]
    is_active: bool
    created_at: datetime
    plan: Literal["free", "pro", "enterprise"]


def column(df: Any, name: str) -> list[Any]:
    """A column's values as Python objects, with nulls as None."""
    if isinstance(df, pl.DataFrame):
        return df[name].to_list()
    return [None if pd.isna(v) else v for v in df[name].tolist()]


def null_count(df: Any, name: str) -> int:
    if isinstance(df, pl.DataFrame):
        return df[name].null_count()
    return int(df[name].isna().sum())


def assert_frame_equal(left: Any, right: Any) -> None:
    if isinstance(left, pl.DataFrame):
        pl_testing.assert_frame_equal(left, right)
    else:
        pd.testing.assert_frame_equal(left, right, check_frame_type=False)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("null_rate", [0.0, 0.1, 1.0])
@pytest.mark.parametrize("edges", [False, True])
def test_generate_returns_a_validated_dataframe_of_the_schema(
    backend: Backend, seed: int, null_rate: float, edges: bool
):
    df = generate(UserSchema, backend, rows=1000, seed=seed, null_rate=null_rate, edges=edges)

    assert isinstance(df, DATAFRAME_CLASSES[backend])
    assert len(df) == 1000


@pytest.mark.parametrize("backend", BACKENDS)
def test_generate_is_reproducible_from_the_seed(backend: Backend):
    first = generate(UserSchema, backend, rows=100, seed=7)
    second = generate(UserSchema, backend, rows=100, seed=7)

    assert_frame_equal(first, second)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fewer_rows_keep_the_leading_rows(backend: Backend):
    """Shrinking the row count must not change the rows that remain."""
    many = generate(UserSchema, backend, rows=50, seed=3, edges=True)
    few = generate(UserSchema, backend, rows=20, seed=3, edges=True)

    assert_frame_equal(many.head(20), few)


@pytest.mark.parametrize("backend", BACKENDS)
def test_generate_spreads_values(backend: Backend):
    df = generate(UserSchema, backend, rows=10_000, seed=0)

    assert len(set(column(df, "user_id"))) > 5_000
    assert len(set(column(df, "name"))) > 5_000
    assert set(column(df, "plan")) == {"free", "pro", "enterprise"}
    assert set(column(df, "is_active")) == {True, False}


@pytest.mark.parametrize("backend", BACKENDS)
def test_null_rate_controls_nulls_in_optional_columns_only(backend: Backend):
    no_nulls = generate(UserSchema, backend, rows=200, seed=0, null_rate=0.0)
    all_nulls = generate(UserSchema, backend, rows=200, seed=0, null_rate=1.0)

    assert null_count(no_nulls, "age") == 0
    assert null_count(all_nulls, "age") == 200
    assert null_count(all_nulls, "note") == 200
    assert null_count(all_nulls, "user_id") == 0


@pytest.mark.parametrize(
    ("backend", "dtypes"),
    [
        (
            "pandas",
            {
                "id": "int64",
                "note": "str" if pd.__version__ >= "3" else "object",
                "score": "float64",
                "age": "Int64",
                "is_active": "bool",
                "created_at": "datetime64[ns]",
            },
        ),
        (
            "polars",
            {
                "id": pl.Int64,
                "note": pl.String,
                "score": pl.Float64,
                "age": pl.Int64,
                "is_active": pl.Boolean,
                "created_at": pl.Datetime("us"),
            },
        ),
    ],
)
def test_columns_get_the_default_dtype_of_their_type(backend: Backend, dtypes: dict[str, Any]):
    df = generate(UserSchema, backend, rows=10, seed=0)

    for name, dtype in dtypes.items():
        assert df[name].dtype == dtype, name


class TemporalSchema(Protocol):
    day: date
    at: datetime
    elapsed: timedelta
    maybe_day: date | None
    maybe_elapsed: timedelta | None
    flag: bool | None


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("edges", [False, True])
def test_generate_dates_times_and_nullable_bools(backend: Backend, edges: bool):
    df = generate(TemporalSchema, backend, rows=500, seed=1, edges=edges)

    assert len(df) == 500


def test_pandas_dates_are_date_objects():
    """As make_empty() gives a date column, so that it compares with datetime.date"""
    df = generate(TemporalSchema, "pandas", rows=200, seed=2, null_rate=0.2)

    for name in ("day", "maybe_day"):
        assert df[name].dtype == object, name
        assert {type(v) for v in column(df, name)} <= {date, type(None)}, name
    assert null_count(df, "maybe_day") > 0


class BoundsSchema(Protocol):
    small: Annotated[int, Range(0, 10)]
    positive: Annotated[float, Gt(0)]
    below: Annotated[int, Lt(-5)]
    at_most: Annotated[float, Le(2.5)]
    half_open: Annotated[float, Ge(1), Lt(2)]
    day: Annotated[date, Range(date(2024, 1, 1), date(2024, 1, 31))]
    at: Annotated[datetime, Gt(datetime(2030, 1, 1))]
    elapsed: Annotated[timedelta, Range(timedelta(0), timedelta(hours=1))]


@pytest.mark.parametrize("backend", BACKENDS)
def test_edges_put_bounds_into_the_values(backend: Backend):
    df = generate(BoundsSchema, backend, rows=2000, seed=0, edges=True)

    assert {0, 10} <= set(column(df, "small"))
    assert -6 in column(df, "below")
    assert 2.5 in column(df, "at_most")
    assert 1.0 in column(df, "half_open")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("seed", range(3))
def test_bounds_are_kept_without_edges(backend: Backend, seed: int):
    df = generate(BoundsSchema, backend, rows=2000, seed=seed, edges=False)

    assert set(column(df, "small")) <= set(range(11))
    assert min(column(df, "positive")) > 0


class LengthSchema(Protocol):
    code: Annotated[str, MinLen(3), MaxLen(5)]
    long: Annotated[str, MinLen(30)]
    empty: Annotated[str, MaxLen(0)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("edges", [False, True])
def test_string_lengths_follow_min_len_and_max_len(backend: Backend, edges: bool):
    df = generate(LengthSchema, backend, rows=1000, seed=0, edges=edges)

    assert {len(v) for v in column(df, "code")} == {3, 4, 5}
    assert set(column(df, "empty")) == {""}


class ChoiceSchema(Protocol):
    status: Annotated[str, In(["pending", "approved", "rejected"])]
    level: Annotated[int, In([1, 5, 10, 50]), Ge(5)]
    size: Literal[1, 2, 3]
    maybe: Literal["a", "b", None]
    toggle: Literal[True]


@pytest.mark.parametrize("backend", BACKENDS)
def test_choices_come_from_literal_and_in_after_the_other_validators(backend: Backend):
    df = generate(ChoiceSchema, backend, rows=1000, seed=0, null_rate=0.1)

    assert set(column(df, "status")) == {"pending", "approved", "rejected"}
    assert set(column(df, "level")) == {5, 10, 50}
    assert set(column(df, "size")) == {1, 2, 3}
    assert set(column(df, "maybe")) == {"a", "b", None}


class DateChoicesSchema(Protocol):
    at: Annotated[datetime, In([date(2020, 1, 1), datetime(2020, 1, 2, 12)])]
    day: Annotated[date, In([date(2020, 1, 1)])]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_date_allowed_in_a_datetime_column_is_generated_as_midnight(backend: Backend):
    """In reads a date as midnight on a datetime column, so it may be generated as such"""
    df = generate(DateChoicesSchema, backend, rows=100, seed=0)

    assert set(column(df, "at")) == {datetime(2020, 1, 1), datetime(2020, 1, 2, 12)}


class MidnightChoicesSchema(Protocol):
    day: Annotated[date, In([datetime(2020, 1, 1), datetime(2020, 1, 2, 12), date(2020, 1, 3)])]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_midnight_datetime_allowed_in_a_date_column_is_generated_as_its_date(
    backend: Backend,
):
    """In reads a naive datetime at midnight as its date on a date column; other times never"""
    df = generate(MidnightChoicesSchema, backend, rows=100, seed=0)

    assert {_as_date(v) for v in column(df, "day")} == {date(2020, 1, 1), date(2020, 1, 3)}


class Datetime64ChoicesSchema(Protocol):
    day: Annotated[
        date,
        In(
            [
                np.datetime64("2020-01-01"),
                np.datetime64("2020-01-02T00:00:00.000"),
                np.datetime64("2020-01-03T12:00"),
            ]
        ),
    ]
    at: Annotated[
        datetime,
        In(
            [
                np.datetime64("2020-01-01"),
                np.datetime64("2020-01-02T12:30:00.123456"),
                # Finer than the microseconds values are generated in
                np.datetime64("2020-01-03T00:00:00.000000001"),
                np.datetime64("NaT", "us"),
            ]
        ),
    ]


@pytest.mark.parametrize("backend", BACKENDS)
def test_datetime64_values_allowed_in_date_and_datetime_columns_are_generated(backend: Backend):
    """In reads a datetime64 as a datetime: midnight ones as their dates on a date column"""
    df = generate(Datetime64ChoicesSchema, backend, rows=100, seed=0)

    assert {_as_date(v) for v in column(df, "day")} == {date(2020, 1, 1), date(2020, 1, 2)}
    assert set(column(df, "at")) == {datetime(2020, 1, 1), datetime(2020, 1, 2, 12, 30, 0, 123456)}


class Timedelta64ChoicesSchema(Protocol):
    wait: Annotated[
        timedelta,
        In(
            [
                np.timedelta64(1, "D"),
                np.timedelta64(1_500, "us"),
                # Finer than the microseconds values are generated in
                np.timedelta64(1_500, "ns"),
                np.timedelta64("NaT", "us"),
            ]
        ),
    ]


@pytest.mark.parametrize("backend", BACKENDS)
def test_timedelta64_values_allowed_in_a_timedelta_column_are_generated(backend: Backend):
    """In reads a timedelta64 as the timedelta it holds"""
    df = generate(Timedelta64ChoicesSchema, backend, rows=100, seed=0)

    assert set(column(df, "wait")) == {timedelta(days=1), timedelta(microseconds=1_500)}


# Bound does not name numpy's values, which pavise accepts as bounds
_datetime64 = cast(Any, np.datetime64)
_timedelta64 = cast(Any, np.timedelta64)


class NumpyBoundsSchema(Protocol):
    # Midnight on 2020-01-01 is before the lower bound, so the first day is 2020-01-02
    day: Annotated[date, Range(_datetime64("2020-01-01T12:00"), _datetime64("2020-01-05"))]
    open_day: Annotated[date, Gt(_datetime64("2020-01-01")), Lt(_datetime64("2020-01-04"))]
    # Bounds finer than microseconds are rounded inwards to the microseconds within them
    at: Annotated[
        datetime,
        Ge(_datetime64("2020-01-01T00:00:00.000000500")),
        Le(_datetime64("2020-01-01T00:00:00.000010999")),
    ]
    open_at: Annotated[
        datetime,
        Gt(_datetime64("2020-01-01T00:00:00.000001")),
        Lt(_datetime64("2020-01-01T00:00:00.000004")),
    ]
    wait: Annotated[timedelta, Range(_timedelta64(1_500, "ns"), _timedelta64(5, "us"))]
    open_wait: Annotated[timedelta, Gt(_timedelta64(1, "s")), Lt(_timedelta64(1_000_002, "us"))]


@pytest.mark.parametrize("backend", BACKENDS)
def test_numpy_bounds_are_rounded_inwards_to_the_values_of_the_column(backend: Backend):
    """The validators compare numpy bounds exactly, so the values generated keep within them"""
    df = generate(NumpyBoundsSchema, backend, rows=500, seed=0, edges=True)

    start = datetime(2020, 1, 1)
    assert {_as_date(v) for v in column(df, "day")} == {date(2020, 1, d) for d in range(2, 6)}
    assert {_as_date(v) for v in column(df, "open_day")} == {date(2020, 1, 2), date(2020, 1, 3)}
    assert {v - start for v in column(df, "at")} == {
        timedelta(microseconds=m) for m in range(1, 11)
    }
    assert {v - start for v in column(df, "open_at")} == {
        timedelta(microseconds=2),
        timedelta(microseconds=3),
    }
    assert set(column(df, "wait")) == {timedelta(microseconds=m) for m in range(2, 6)}
    assert set(column(df, "open_wait")) == {timedelta(microseconds=1_000_001)}


def _as_date(value: Any) -> date:
    return value.date() if isinstance(value, datetime) else value


class UniqueSchema(Protocol):
    id: Annotated[int, Unique()]
    name: Annotated[str, Unique(), MaxLen(3)]
    score: Annotated[float, Unique()]
    day: Annotated[date, Unique()]
    maybe: Annotated[int | None, Unique(), Range(0, 1_000_000)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("edges", [False, True])
def test_unique_columns_have_no_duplicates(backend: Backend, edges: bool):
    df = generate(UniqueSchema, backend, rows=5000, seed=0, null_rate=0.5, edges=edges)

    # Validation already rejects duplicates; nulls are duplicates of each other too
    assert null_count(df, "maybe") <= 1


class FewValuesSchema(Protocol):
    slot: Annotated[int, Unique(), Range(1, 5)]
    ok: Annotated[int, Range(1, 5)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_max_rows_is_lowered_to_what_unique_columns_can_hold(backend: Backend):
    strategy = dataframes(FewValuesSchema, backend, max_rows=100)
    quick = settings(database=None, max_examples=200)

    assert len(find(strategy, lambda df: len(df) >= 5, settings=quick)) == 5
    with pytest.raises(NoSuchExample):
        find(strategy, lambda df: len(df) > 5, settings=quick)


@pytest.mark.parametrize("backend", BACKENDS)
def test_min_rows_above_what_unique_columns_can_hold_is_rejected(backend: Backend):
    with pytest.raises(InvalidArgument, match="slot"):
        dataframes(FewValuesSchema, backend, min_rows=6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_strategy_draws_validated_dataframes_within_the_row_bounds(backend: Backend):
    @settings(max_examples=30, database=None, deadline=None)
    @given(dataframes(UserSchema, backend, min_rows=3, max_rows=40))
    def check(df: Any):
        assert isinstance(df, DATAFRAME_CLASSES[backend])
        assert 3 <= len(df) <= 40

    check()


@pytest.mark.parametrize("backend", BACKENDS)
def test_max_rows_defaults_to_1000(backend: Backend):
    rows = []

    @settings(max_examples=100, database=None, deadline=None)
    @given(dataframes(UserSchema, backend))
    def check(df: Any):
        rows.append(len(df))

    check()
    assert max(rows) <= 1000
    assert min(rows) == 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_failing_examples_shrink_to_fewer_rows(backend: Backend):
    df = find(
        dataframes(UserSchema, backend, max_rows=10_000),
        lambda df: len(df) >= 3,
        settings=settings(database=None),
    )

    assert len(df) == 3


@pytest.mark.parametrize("backend", BACKENDS)
def test_failing_examples_shrink_to_no_nulls(backend: Backend):
    df = find(
        dataframes(UserSchema, backend, min_rows=5, max_rows=5),
        lambda df: True,
        settings=settings(database=None),
    )

    assert null_count(df, "age") == 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_rows": -1}, "min_rows"),
        ({"min_rows": 5, "max_rows": 4}, "max_rows"),
    ],
)
def test_invalid_row_bounds_are_rejected(kwargs: dict[str, Any], message: str):
    with pytest.raises(InvalidArgument, match=message):
        dataframes(UserSchema, "pandas", **kwargs)


def test_unknown_backend_is_rejected():
    with pytest.raises(InvalidArgument, match="backend"):
        dataframes(UserSchema, "spark")  # type: ignore[arg-type]


class FewFloatsSchema(Protocol):
    tiny: Annotated[float, Unique(), Range(0.0, 5e-324)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_unique_floats_count_the_floats_between_their_bounds(backend: Backend):
    df = generate(FewFloatsSchema, backend, rows=2, seed=0)

    assert sorted(column(df, "tiny")) == [0.0, 5e-324]
    with pytest.raises(InvalidArgument, match="'tiny'.*2 distinct"):
        dataframes(FewFloatsSchema, backend, min_rows=3)


class HugeFloatsSchema(Protocol):
    above: Annotated[float, Unique(), Gt(1e31)]
    below: Annotated[float, Unique(), Lt(-1e31)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_unique_floats_beyond_a_huge_bound_spread_out(backend: Backend):
    df = generate(HugeFloatsSchema, backend, rows=100, seed=0)

    assert len(df) == 100


class NumpyArgumentsSchema(Protocol):
    level: Annotated[int, In([np.int64(1), np.int64(2)])]
    ratio: Annotated[float, In([np.float32(0.5), np.int64(1)])]


@pytest.mark.parametrize("backend", BACKENDS)
def test_numpy_numbers_in_allowed_values_are_generated(backend: Backend):
    df = generate(NumpyArgumentsSchema, backend, rows=100, seed=0)

    assert set(column(df, "level")) == {1, 2}
    assert set(column(df, "ratio")) == {0.5, 1.0}


def test_negative_rows_are_rejected():
    with pytest.raises(InvalidArgument, match="rows"):
        generate(UserSchema, "pandas", rows=-1, seed=0)


class NoColumnsSchema(Protocol): ...


def test_a_pandas_dataframe_without_columns_still_has_rows():
    assert len(generate(NoColumnsSchema, "pandas", rows=5, seed=0)) == 5


def test_a_polars_dataframe_without_columns_has_no_rows():
    assert len(first_example(dataframes(NoColumnsSchema, "polars"))) == 0
    with pytest.raises(InvalidArgument, match="no columns"):
        dataframes(NoColumnsSchema, "polars", min_rows=1)
    with pytest.raises(InvalidArgument, match="no columns"):
        generate(NoColumnsSchema, "polars", rows=1, seed=0)


class OptionalInSchema(Protocol):
    status: Annotated[str | None, In(["open", "closed"])]
    level: Annotated[int | None, In([1, 2, 3])]


@pytest.mark.parametrize("backend", BACKENDS)
def test_optional_columns_with_in_get_nulls_and_allowed_values(backend: Backend):
    df = generate(OptionalInSchema, backend, rows=500, seed=0, null_rate=0.5)

    assert set(column(df, "status")) == {"open", "closed", None}
    assert set(column(df, "level")) == {1, 2, 3, None}
