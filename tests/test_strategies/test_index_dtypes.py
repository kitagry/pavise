"""The pandas index, and columns annotated with a pandas or polars dtype."""

import math
import warnings
from dataclasses import make_dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Any, Literal, Protocol

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from hypothesis import find, settings
from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument

from pavise._strategies.strategy import Backend, dataframes, generate
from pavise.checks import Key, UniqueKeys
from pavise.polars import DataFrame as PolarsDataFrame
from pavise.types import NotRequiredColumn
from pavise.validators import Ge, Gt, In, Le, Lt, MaxLen, MinLen, Range, Regex, Unique

from ._examples import first_example

BACKENDS: list[Backend] = ["pandas", "polars"]
QUICK = settings(max_examples=50, database=None, deadline=None)


def annotated(dtype: Any, *metadata: Any) -> Any:
    """``Annotated[dtype, *metadata]``; dtype may be an instance like ``pl.Datetime("ms")``."""
    return Annotated[(dtype, *metadata)]


def resolve(schema: Any) -> type:
    """A schema, or the schema a factory builds."""
    return schema if isinstance(schema, type) else schema()


def values(series: Any) -> list[Any]:
    """Values as Python objects, with nulls as None."""
    if isinstance(series, pl.Series):
        return series.to_list()
    return [None if pd.isna(v) else v for v in list(series)]


class UserSchema(Protocol):
    __index__: Annotated[int, "user_id", Range(0, 99), Unique()]
    name: str


def test_the_pandas_index_is_generated_like_a_column():
    df = generate(UserSchema, "pandas", rows=100, seed=0)

    assert df.index.name == "user_id"
    assert sorted(df.index) == list(range(100))
    with pytest.raises(InvalidArgument, match=r"'__index__'.*100 distinct"):
        dataframes(UserSchema, "pandas", min_rows=101)


class RegionSchema(Protocol):
    __index__: Annotated[tuple[str, int], ("region", "user_id"), Unique()]
    sales: float


def test_a_tuple_index_is_a_multi_index():
    df = generate(RegionSchema, "pandas", rows=200, seed=1)

    assert isinstance(df.index, pd.MultiIndex)
    assert list(df.index.names) == ["region", "user_id"]
    assert all(isinstance(v, str) for v in df.index.get_level_values(0))
    # Unique applies to each level, as when pavise validates
    assert df.index.get_level_values(1).is_unique


class MaybeIndexSchema(Protocol):
    __index__: int | None
    a: int


def test_an_optional_index_gets_nulls():
    df = find(
        dataframes(MaybeIndexSchema, "pandas"),
        lambda df: df.index.isna().any() and df.index.notna().any(),
        settings=QUICK,
    )

    assert df.index.isna().any()


def test_fewer_rows_keep_the_leading_index_values():
    many = generate(UserSchema, "pandas", rows=60, seed=2)
    few = generate(UserSchema, "pandas", rows=20, seed=2)

    assert list(many.index[:20]) == list(few.index)


class IdSchema(Protocol):
    __index__: Annotated[int, Range(0, 99), Unique()]
    name: str


def test_polars_has_no_index_and_validates_index_as_a_column():
    df = generate(IdSchema, "polars", rows=100, seed=0)

    assert df.columns == ["__index__", "name"]
    assert sorted(df["__index__"].to_list()) == list(range(100))


class LiteralIndexSchema(Protocol):
    __index__: Literal["a", "b"]


class DtypeIndexSchema(Protocol):
    __index__: pd.Int64Dtype


class MissingIndexSchema(Protocol):
    __index__: NotRequiredColumn[int]


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        (LiteralIndexSchema, r"'__index__'.*Literal"),
        (DtypeIndexSchema, r"'__index__'.*Int64Dtype"),
        (MissingIndexSchema, r"'__index__'.*NotRequiredColumn"),
    ],
)
def test_index_types_pavise_does_not_validate_are_rejected_on_creation(schema: type, message: str):
    with pytest.raises(InvalidArgument, match=message):
        dataframes(resolve(schema), "pandas")


PANDAS_DTYPES: list[tuple[Any, Any]] = [
    (pd.Int8Dtype, pd.Int8Dtype()),
    (pd.Int16Dtype(), pd.Int16Dtype()),
    (pd.Int32Dtype, pd.Int32Dtype()),
    (pd.Int64Dtype, pd.Int64Dtype()),
    (pd.UInt8Dtype, pd.UInt8Dtype()),
    (pd.UInt64Dtype(), pd.UInt64Dtype()),
    (pd.Float32Dtype, pd.Float32Dtype()),
    (pd.Float64Dtype(), pd.Float64Dtype()),
    (pd.BooleanDtype, pd.BooleanDtype()),
    (pd.StringDtype("python"), pd.StringDtype("python")),
    (pd.StringDtype("pyarrow"), pd.StringDtype("pyarrow")),
    (pd.CategoricalDtype(["a", "b", "c"]), pd.CategoricalDtype(["a", "b", "c"])),
    (pd.DatetimeTZDtype("ns", "Asia/Tokyo"), pd.DatetimeTZDtype("ns", "Asia/Tokyo")),
]


@pytest.mark.parametrize(("annotation", "dtype"), PANDAS_DTYPES)
@pytest.mark.parametrize("edges", [False, True])
def test_pandas_dtype_annotations_give_columns_of_that_dtype(
    annotation: Any, dtype: Any, edges: bool
):
    schema = make_dataclass("Schema", [("value", annotation)])

    df = generate(resolve(schema), "pandas", rows=300, seed=3, edges=edges)

    assert df["value"].dtype == dtype


# Only classes can be written in a union with None
@pytest.mark.parametrize(
    ("annotation", "dtype"), [d for d in PANDAS_DTYPES if isinstance(d[0], type)]
)
def test_optional_pandas_dtype_columns_get_nulls(annotation: Any, dtype: Any):
    schema = make_dataclass("Schema", [("value", annotation | None)])

    df = generate(resolve(schema), "pandas", rows=300, seed=3, null_rate=0.5)

    assert df["value"].dtype == dtype
    assert df["value"].isna().any()


class SmallIntsSchema(Protocol):
    tiny: Annotated[pd.Int8Dtype, Range(-500, 500)]
    byte: Annotated[pd.UInt8Dtype, Unique()]


def test_pandas_integer_dtypes_bound_the_values():
    df = generate(SmallIntsSchema, "pandas", rows=256, seed=4, edges=True)

    assert -128 <= df["tiny"].min() and df["tiny"].max() <= 127
    assert sorted(df["byte"]) == list(range(256))
    with pytest.raises(InvalidArgument, match=r"'byte'.*256 distinct"):
        dataframes(SmallIntsSchema, "pandas", min_rows=257)


POLARS_DTYPES: list[tuple[Any, Any]] = [
    (pl.Int8, pl.Int8),
    (pl.Int16(), pl.Int16),
    (pl.Int32, pl.Int32),
    (pl.UInt8, pl.UInt8),
    (pl.UInt32(), pl.UInt32),
    (pl.UInt64, pl.UInt64),
    (pl.Float32, pl.Float32),
    (pl.Float64(), pl.Float64),
    (pl.Boolean, pl.Boolean),
    (pl.String, pl.String),
    (pl.Utf8(), pl.String),
    (pl.Date, pl.Date),
    (pl.Datetime, pl.Datetime("us")),
    (pl.Datetime("ms", "UTC"), pl.Datetime("ms", "UTC")),
    (pl.Duration("ns"), pl.Duration("ns")),
    (pl.Enum(["a", "b", "c"]), pl.Enum(["a", "b", "c"])),
    (pl.Categorical, pl.Categorical),
]


@pytest.mark.parametrize(("annotation", "dtype"), POLARS_DTYPES)
@pytest.mark.parametrize("edges", [False, True])
def test_polars_dtype_annotations_give_columns_of_that_dtype(
    annotation: Any, dtype: Any, edges: bool
):
    schema = make_dataclass("Schema", [("value", annotation)])

    df = generate(resolve(schema), "polars", rows=300, seed=3, edges=edges)

    assert df["value"].dtype == dtype


@pytest.mark.parametrize(
    ("annotation", "dtype"), [d for d in POLARS_DTYPES if isinstance(d[0], type)]
)
def test_optional_polars_dtype_columns_get_nulls(annotation: Any, dtype: Any):
    schema = make_dataclass("Schema", [("value", annotation | None)])

    df = generate(resolve(schema), "polars", rows=300, seed=3, null_rate=0.5)

    assert df["value"].dtype == dtype
    assert df["value"].null_count() > 0


# Annotations calling a dtype are no type expressions for type checkers
def enum_schema() -> type:
    return make_dataclass(
        "EnumSchema",
        [("size", annotated(pl.Enum(["s", "m", "l"]), In(["s", "m"]))), ("kind", pl.Categorical)],
    )


def test_enum_values_are_its_categories_narrowed_by_in():
    df = generate(enum_schema(), "polars", rows=100, seed=5)

    assert set(values(df["size"])) == {"s", "m"}


class CategoricalStringSchema(Protocol):
    code: Annotated[pl.Categorical, MinLen(2), MaxLen(3), Regex("[a-c]+")]


def enum_string_schema() -> type:
    return make_dataclass(
        "EnumStringSchema",
        [("size", annotated(pl.Enum(["s", "m", "ml", "xl", "xxl"]), MinLen(2), Regex("x+l")))],
    )


def test_string_validators_bound_categorical_values():
    df = first_example(dataframes(CategoricalStringSchema, "polars", min_rows=20))

    assert df["code"].dtype == pl.Categorical
    assert all(2 <= len(v) <= 3 and set(v) <= set("abc") for v in values(df["code"]))
    assert isinstance(PolarsDataFrame[CategoricalStringSchema](df), pl.DataFrame)


def test_string_validators_narrow_enum_values():
    schema = enum_string_schema()
    df = generate(schema, "polars", rows=100, seed=8)

    assert set(values(df["size"])) == {"xl", "xxl"}
    assert isinstance(PolarsDataFrame[schema](df), pl.DataFrame)


def window_schema() -> type:
    return make_dataclass(
        "WindowSchema",
        [
            (
                "start",
                annotated(pl.Datetime("ms"), Range(datetime(2020, 1, 1), datetime(2020, 12, 31))),
            ),
            ("day", annotated(pl.Date, Range(date(2020, 1, 1), date(2020, 1, 31)))),
            ("small", annotated(pl.Int16, Range(0, 10**6))),
        ],
    )


def test_polars_dtypes_keep_the_bounds_of_their_validators():
    df = generate(window_schema(), "polars", rows=300, seed=6, edges=True)

    assert df["start"].min() >= datetime(2020, 1, 1)
    assert df["day"].max() <= date(2020, 1, 31)
    assert df["small"].max() <= 2**15 - 1


class NoCategoriesSchema(Protocol):
    value: pd.CategoricalDtype


ArrowSchema = make_dataclass("ArrowSchema", [("value", pd.ArrowDtype(pa.int64()))])


def bounded_tz_schema() -> type:
    return make_dataclass(
        "BoundedTzSchema",
        [
            (
                "value",
                annotated(
                    pd.DatetimeTZDtype("ns", "UTC"),
                    Range(datetime(2020, 1, 1), datetime(2021, 1, 1)),
                ),
            )
        ],
    )


class UniqueFloat32Schema(Protocol):
    value: Annotated[pd.Float32Dtype, Unique()]


class DecimalSchema(Protocol):
    value: pl.Decimal


class TimeSchema(Protocol):
    value: pl.Time


class PandasDtypeSchema(Protocol):
    value: pd.Int32Dtype


class PolarsDtypeSchema(Protocol):
    value: pl.Int32


@pytest.mark.parametrize(
    ("schema", "backend", "message"),
    [
        (NoCategoriesSchema, "pandas", r"'value'.*CategoricalDtype"),
        (ArrowSchema, "pandas", r"'value'.*int64\[pyarrow\]"),
        (bounded_tz_schema, "pandas", r"'value'.*Range"),
        (UniqueFloat32Schema, "pandas", r"'value'.*Unique.*Float32"),
        (DecimalSchema, "polars", r"'value'.*Decimal"),
        (TimeSchema, "polars", r"'value'.*Time"),
        (PandasDtypeSchema, "polars", r"'value'.*Int32Dtype.*pandas"),
        (PolarsDtypeSchema, "pandas", r"'value'.*Int32.*polars"),
    ],
)
def test_unsupported_dtypes_are_rejected_on_creation(schema: type, backend: Backend, message: str):
    with pytest.raises(InvalidArgument, match=message):
        dataframes(resolve(schema), backend)


class Float32ChoicesSchema(Protocol):
    pandas_value: Annotated[pd.Float32Dtype, In([0.5, 16777217.0, 0.1])]


Float32ChoicesPolarsSchema = make_dataclass(
    "Float32ChoicesPolarsSchema", [("value", Annotated[pl.Float32, In([0.5, 16777217.0, 0.1])])]
)


@pytest.mark.parametrize(
    ("schema", "backend", "column"),
    [
        (Float32ChoicesSchema, "pandas", "pandas_value"),
        (Float32ChoicesPolarsSchema, "polars", "value"),
    ],
)
def test_single_precision_columns_pick_only_choices_they_can_hold(
    schema: type, backend: Backend, column: str
):
    df = generate(resolve(schema), backend, rows=100, seed=0)

    assert set(values(df[column])) == {0.5}


TinyFloat32Schema = make_dataclass(
    "TinyFloat32Schema",
    [("value", Annotated[pl.Float32, Range(0.0, 1e-100), Lt(1e-100)])],
)


def test_polars_single_precision_bounds_hold_after_rounding_the_bound():
    # polars compares with the bound rounded to single precision, 0.0, so no value is left
    with pytest.raises(InvalidArgument, match=r"'value'.*no value"):
        dataframes(TinyFloat32Schema, "polars")


FLOAT32_DTYPES: dict[Backend, Any] = {"pandas": pd.Float32Dtype, "polars": pl.Float32}
JUST_ABOVE_ONE = math.nextafter(1.0, math.inf)
JUST_BELOW_ONE = math.nextafter(1.0, -math.inf)
FLOAT32_MAX = float(np.finfo(np.float32).max)
# Rounds to infinity in single precision
HALFWAY_TO_INFINITY = 3.4028235677973366e38


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "bounds",
    [
        # JUST_ABOVE_ONE and JUST_BELOW_ONE round to 1.0 in single precision, which a strict
        # bound on them then excludes
        [Lt(JUST_ABOVE_ONE)],
        [Gt(JUST_BELOW_ONE)],
        [Gt(JUST_BELOW_ONE), Lt(JUST_ABOVE_ONE + 1)],
    ],
)
def test_single_precision_strict_bounds_exclude_the_value_they_round_to(
    backend: Backend, bounds: list[Any]
):
    schema = make_dataclass("Schema", [("value", annotated(FLOAT32_DTYPES[backend], *bounds))])

    # Edges put the bounds themselves in the rows; generate raises for rows that break them
    df = generate(schema, backend, rows=1_000, seed=0, edges=True)

    assert 1.0 not in values(df["value"])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "bounds",
    [
        # 5e-324 rounds to 0.0 in single precision, which Lt then excludes
        [Range(0.0, 5e-324), Lt(5e-324)],
        # Nothing is above infinity
        [Gt(HALFWAY_TO_INFINITY)],
        [Lt(-HALFWAY_TO_INFINITY)],
    ],
)
def test_single_precision_strict_bounds_can_leave_no_value(backend: Backend, bounds: list[Any]):
    schema = make_dataclass("Schema", [("value", annotated(FLOAT32_DTYPES[backend], *bounds))])

    with pytest.raises(InvalidArgument, match=r"'value'.*no value"):
        dataframes(schema, backend)


class Float32KeySchema(UniqueKeys[Key[Literal["flag", "value"]]], Protocol):
    flag: bool
    value: pd.Float32Dtype


def test_unique_keys_over_single_precision_columns_are_rejected_on_creation():
    with pytest.raises(InvalidArgument, match=r"\['flag', 'value'\].*single-precision"):
        dataframes(Float32KeySchema, "pandas")


class Float32SingleKeySchema(UniqueKeys[Key[Literal["value"]]], Protocol):
    value: pd.Float32Dtype


def test_a_single_column_key_over_a_single_precision_column_is_rejected_on_creation():
    with pytest.raises(InvalidArgument, match=r"\['value'\].*single-precision"):
        dataframes(Float32SingleKeySchema, "pandas")


def bounded_categorical_schema() -> type:
    return make_dataclass(
        "BoundedCategoricalSchema",
        [("value", annotated(pd.CategoricalDtype([1, 2, 3]), Range(0, 2)))],
    )


ShortNamesSchema = make_dataclass(
    "ShortNamesSchema", [("__index__", Annotated[tuple[int, str], ("a",)]), ("b", int)]
)

StringNamesSchema = make_dataclass(
    "StringNamesSchema", [("__index__", Annotated[tuple[int, str], "ab"]), ("b", int)]
)


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        (bounded_categorical_schema, r"'value'.*Range.*category"),
        (ShortNamesSchema, r"'__index__'.*2 names"),
        (StringNamesSchema, r"'__index__'.*2 names"),
    ],
)
def test_schemas_pavise_rejects_are_rejected_on_creation(schema: type, message: str):
    with pytest.raises(InvalidArgument, match=message):
        dataframes(resolve(schema), "pandas")


def milliseconds_schema() -> type:
    return make_dataclass(
        "MillisecondsSchema",
        [
            (
                "at",
                annotated(
                    pl.Datetime("ms"),
                    Unique(),
                    Range(datetime(2020, 1, 1), datetime(2020, 1, 1, 0, 0, 1)),
                ),
            ),
            ("after", annotated(pl.Datetime("ms"), Gt(datetime(2020, 1, 1, 0, 0, 0, 500)))),
            ("took", annotated(pl.Duration("ms"), Gt(timedelta(0)))),
        ],
    )


def seconds_tz_schema() -> type:
    return make_dataclass(
        "SecondsTzSchema", [("at", annotated(pd.DatetimeTZDtype("s", "UTC"), Unique()))]
    )


@pytest.mark.parametrize(
    ("schema", "backend"), [(milliseconds_schema, "polars"), (seconds_tz_schema, "pandas")]
)
def test_coarse_time_units_keep_unique_values_and_bounds(schema: type, backend: Backend):
    # Validation rejects the DataFrame if truncating values to the unit broke them
    df = generate(resolve(schema), backend, rows=1000, seed=0, edges=True)

    assert len(df) == 1000


def test_coarse_time_units_count_only_their_own_values():
    # One second holds 1001 milliseconds, from its start to its end
    with pytest.raises(InvalidArgument, match=r"'at'.*1001 distinct"):
        dataframes(milliseconds_schema(), "polars", min_rows=1002, max_rows=1002)


def test_single_precision_overflow_does_not_warn():
    class Schema(Protocol):
        value: pd.Float32Dtype

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        generate(Schema, "pandas", rows=1000, seed=0, edges=True)


def millisecond_schema() -> type:
    return make_dataclass("MillisecondSchema", [("at", annotated(pl.Datetime("ms"), Unique()))])


def test_override_values_finer_than_the_unit_are_cut_to_it():
    strategy = dataframes(
        millisecond_schema(),
        "polars",
        overrides={"at": st.datetimes(datetime(2020, 1, 1), datetime(2021, 1, 1))},
        min_rows=5,
    )

    df = first_example(strategy)

    assert all(v.microsecond % 1000 == 0 for v in values(df["at"]))


def tokyo_schema() -> type:
    return make_dataclass("TokyoSchema", [("at", pd.DatetimeTZDtype("ns", "Asia/Tokyo"))])


def test_overrides_of_a_time_zone_column_take_aware_datetimes():
    utc = st.just(UTC)
    strategy = dataframes(
        tokyo_schema(),
        "pandas",
        overrides={"at": st.datetimes(datetime(2020, 1, 1), datetime(2021, 1, 1), timezones=utc)},
        min_rows=1,
    )

    df = first_example(strategy)

    assert all(datetime(2020, 1, 1, tzinfo=UTC) <= v for v in values(df["at"]))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("bounds", "allowed"),
    [
        # numpy < 2 compares single-precision values with bounds beyond them in double
        # precision, and numpy >= 2 and polars with the bounds rounded to single precision
        ([Range(-HALFWAY_TO_INFINITY, -1.0)], lambda v: -FLOAT32_MAX <= v <= -1.0),
        ([Range(1.0, HALFWAY_TO_INFINITY)], lambda v: 1.0 <= v <= FLOAT32_MAX),
        ([Ge(math.nextafter(FLOAT32_MAX, math.inf))], lambda v: v == math.inf),
        ([Le(-math.nextafter(FLOAT32_MAX, math.inf))], lambda v: v == -math.inf),
        # numpy < 2 compares in double precision from 3.4e38 on, below the largest float32,
        # where this bound rounds outwards to a single-precision value below it
        ([Range(-3.4024096038173265e38, 0.0)], lambda v: v >= -3.4024096038173265e38),
        ([Range(0.0, 3.4024096038173265e38)], lambda v: v <= 3.4024096038173265e38),
    ],
)
def test_single_precision_bounds_beyond_single_precision_hold_on_every_numpy(
    backend: Backend, bounds: list[Any], allowed: Any
):
    schema = make_dataclass("Schema", [("value", annotated(FLOAT32_DTYPES[backend], *bounds))])

    df = generate(schema, backend, rows=1_000, seed=0, edges=True)

    assert all(allowed(v) for v in values(df["value"]) if v is not None)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "bound",
    [
        # pandas compares with these unrounded, in double precision, where the single-precision
        # value each rounds to lies outside it
        Ge(np.float64(0.7)),
        Le(np.float64(0.1)),
        Ge(Decimal("0.7")),
        Le(Decimal("0.1")),
        # Bound does not name numpy integers, which pavise accepts as bounds at runtime
        Ge(np.int64(16_777_217)),  # pyright: ignore[reportArgumentType]
    ],
)
def test_single_precision_bounds_compared_unrounded_hold(backend: Backend, bound: Any):
    schema = make_dataclass("Schema", [("value", annotated(FLOAT32_DTYPES[backend], bound))])

    # Edges put the bounds themselves in the rows; generate raises for rows that break them
    generate(schema, backend, rows=1_000, seed=0, edges=True)
