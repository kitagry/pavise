from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from functools import cached_property
from typing import Annotated, Any, ClassVar, Literal, Optional, Protocol, TypedDict, Union, cast

import pandas as pd
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame
from pavise.types import NotRequiredColumn
from pavise.validators import Ge, MinLen, Range, Regex, Unique


class SimpleSchema(Protocol):
    a: int


class MultiTypeSchema(Protocol):
    int_col: int
    float_col: float
    str_col: str
    bool_col: bool


class DatetimeSchema(Protocol):
    created_at: datetime
    event_date: date
    duration: timedelta


class OptionalSchema(Protocol):
    user_id: int
    email: Optional[str]
    age: Optional[int]


class PandasDtypeSchema(Protocol):
    category: pd.CategoricalDtype
    value: Optional[pd.Int64Dtype]


class LiteralSchema(Protocol):
    status: Literal["pending", "approved", "rejected"]
    priority: Literal[1, 2, 3]


class NotRequiredSchema(Protocol):
    user_id: int
    name: str
    age: NotRequiredColumn[int]
    email: NotRequiredColumn[Optional[str]]


class DateSchema(Protocol):
    event_date: date


class NullableDateSchema(Protocol):
    event_date: Optional[date]


def test_dataframe_class_getitem_returns_class():
    """DataFrame[Schema] returns a class"""
    type_of = DataFrame[SimpleSchema]
    assert isinstance(type_of, type)


def test_dataframe_with_schema_validates_correct_dataframe():
    """DataFrame[Schema](df) passes validation for correct DataFrame"""
    df = pd.DataFrame({"a": [1, 2, 3]})
    result = DataFrame[SimpleSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_schema_raises_on_missing_column():
    """DataFrame[Schema](df) raises error for missing column"""
    df = pd.DataFrame({"b": [1, 2, 3]})
    with pytest.raises(ValidationError, match="Column 'a': missing"):
        DataFrame[SimpleSchema](df)


def test_dataframe_with_schema_raises_on_wrong_type():
    """DataFrame[Schema](df) raises error for wrong type"""
    df = pd.DataFrame({"a": ["x", "y", "z"]})
    with pytest.raises(ValidationError, match="Column 'a': expected int"):
        DataFrame[SimpleSchema](df)


def test_dataframe_multiple_types():
    """Support multiple types"""
    df = pd.DataFrame(
        {
            "int_col": [1, 2, 3],
            "float_col": [1.0, 2.5, 3.7],
            "str_col": ["a", "b", "c"],
            "bool_col": [True, False, True],
        }
    )
    result = DataFrame[MultiTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_extra_columns():
    """Extra columns are ignored during validation"""
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    result = DataFrame[SimpleSchema](df)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_datetime_types():
    """Support datetime, date, and timedelta types"""
    df = pd.DataFrame(
        {
            "created_at": pd.to_datetime(["2024-01-01 12:00:00", "2024-01-02 13:30:00"]),
            "event_date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "duration": pd.to_timedelta(["1 days", "2 days 3 hours"]),
        }
    )
    result = DataFrame[DatetimeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_datetime_type_raises_on_wrong_type():
    """DataFrame raises error when datetime column has wrong type"""
    df = pd.DataFrame(
        {
            "created_at": ["2024-01-01", "2024-01-02"],  # string instead of datetime
            "event_date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "duration": pd.to_timedelta(["1 days", "2 days"]),
        }
    )
    with pytest.raises(ValidationError, match="Column 'created_at': expected datetime"):
        DataFrame[DatetimeSchema](df)


def test_dataframe_date_type_raises_on_wrong_type():
    """DataFrame raises error when date column has wrong type"""
    df = pd.DataFrame(
        {
            "created_at": pd.to_datetime(["2024-01-01 12:00:00", "2024-01-02 13:30:00"]),
            "event_date": [1, 2],  # int instead of date
            "duration": pd.to_timedelta(["1 days", "2 days"]),
        }
    )
    with pytest.raises(ValidationError, match="Column 'event_date': expected date"):
        DataFrame[DatetimeSchema](df)


def test_dataframe_timedelta_type_raises_on_wrong_type():
    """DataFrame raises error when timedelta column has wrong type"""
    df = pd.DataFrame(
        {
            "created_at": pd.to_datetime(["2024-01-01 12:00:00", "2024-01-02 13:30:00"]),
            "event_date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "duration": [1.5, 2.5],  # float instead of timedelta
        }
    )
    with pytest.raises(ValidationError, match="Column 'duration': expected timedelta"):
        DataFrame[DatetimeSchema](df)


def test_dataframe_raises_on_null_values_in_int_column():
    """DataFrame raises error when int column contains null values"""
    df = pd.DataFrame({"a": [1, 2, None]})
    with pytest.raises(
        ValidationError, match="Column 'a': is non-optional but contains null values"
    ):
        DataFrame[SimpleSchema](df)


def test_dataframe_raises_on_null_values_in_str_column():
    """DataFrame raises error when str column contains null values"""
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", None, "z"]})

    class SchemaWithStr(Protocol):
        a: int
        b: str

    with pytest.raises(
        ValidationError, match="Column 'b': is non-optional but contains null values"
    ):
        DataFrame[SchemaWithStr](df)


def test_dataframe_optional_int_accepts_null_values():
    """DataFrame with Optional[int] accepts null values"""
    df = pd.DataFrame(
        {"user_id": [1, 2, 3], "email": ["a@b.com", None, "c@d.com"], "age": [20, None, 30]}
    ).astype({"age": "Int64"})
    result = DataFrame[OptionalSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_optional_str_contains_int():
    """DataFrame with Optional[int] accepts null values"""
    df = pd.DataFrame({"email": ["a@b.com", None, 2]})

    class OptionalStrSchema(Protocol):
        email: Optional[str]

    with pytest.raises(ValidationError, match="Column 'email': expected str, got object"):
        DataFrame[OptionalStrSchema](df)


def test_dataframe_optional_type_raises_on_wrong_type():
    """DataFrame with Optional[int] still raises error for wrong type"""
    df = pd.DataFrame(
        {
            "user_id": [1, 2, 3],
            "email": ["a@b.com", "b@c.com", "c@d.com"],
            "age": ["20", "25", "30"],
        }
    )
    with pytest.raises(ValidationError, match="Column 'age': expected int, got (object|str)"):
        DataFrame[OptionalSchema](df)


ALL_NULL_BASE_TYPES = [int, float, str, bool, datetime, date, timedelta]


def _single_column_schema(annotation: object) -> type:
    # Built dynamically because string annotations cannot see a parametrized local type.
    return type("AllNullSchema", (cast(type, Protocol),), {"__annotations__": {"v": annotation}})


@pytest.mark.parametrize("base_type", ALL_NULL_BASE_TYPES)
def test_dataframe_optional_accepts_all_null_column(base_type: type):
    """An all-null column has no values to infer a dtype from, so Optional[T] accepts it"""
    schema = _single_column_schema(Optional[base_type])

    df = pd.DataFrame({"v": [None, None]})
    result = DataFrame[schema](df)
    pd.testing.assert_frame_equal(result, df)


@pytest.mark.parametrize("base_type", [int, float])
def test_dataframe_optional_number_accepts_all_nan_column(base_type: type):
    """pandas stores integers with nulls as float64"""
    schema = _single_column_schema(Optional[base_type])

    df = pd.DataFrame({"v": [float("nan"), float("nan")]})
    result = DataFrame[schema](df)
    pd.testing.assert_frame_equal(result, df)


@pytest.mark.parametrize("base_type", [str, bool, datetime, date, timedelta])
def test_dataframe_optional_rejects_all_nan_column_of_another_type(base_type: type):
    """float64 is a type of its own for a column of another type; coerce rebuilds it"""
    schema = _single_column_schema(Optional[base_type])

    with pytest.raises(ValidationError, match="Column 'v': expected .*, got float64"):
        DataFrame[schema](pd.DataFrame({"v": [float("nan"), float("nan")]}))


ALL_NULL_VALIDATED_TYPES = [
    (float, Range(0, 1)),
    (int, Ge(0)),
    (str, Regex("a+")),
    (str, MinLen(1)),
]


@pytest.mark.parametrize(("base_type", "validator"), ALL_NULL_VALIDATED_TYPES)
def test_dataframe_optional_all_null_column_passes_validators(base_type: type, validator: object):
    """Validators see an all-null Optional column as nulls of the declared type, which they skip"""
    schema = _single_column_schema(Annotated[Optional[base_type], validator])

    df = pd.DataFrame({"v": [None, None]})
    result = DataFrame[schema](df)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_non_optional_rejects_all_null_column():
    """A non-optional column still rejects an all-null column"""

    class NonOptionalSchema(Protocol):
        v: float

    df = pd.DataFrame({"v": [None, None]})
    with pytest.raises(
        ValidationError, match="Column 'v': is non-optional but contains null values"
    ):
        DataFrame[NonOptionalSchema](df)


def test_dataframe_optional_rejects_non_null_object_column():
    """Optional[T] still rejects a column with non-null values of the wrong type"""

    class OptionalFloatSchema(Protocol):
        v: Optional[float]

    df = pd.DataFrame({"v": [None, "x"]})
    with pytest.raises(ValidationError, match="Column 'v': expected float, got (object|str)"):
        DataFrame[OptionalFloatSchema](df)


def test_dataframe_pandas_categorical_dtype():
    """DataFrame accepts pandas CategoricalDtype"""
    df = pd.DataFrame(
        {
            "category": pd.Categorical(["A", "B", "A"]),
            "value": pd.array([1, 2, None], dtype=pd.Int64Dtype()),
        }
    )
    result = DataFrame[PandasDtypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_pandas_dtype_raises_on_wrong_type():
    """DataFrame raises error when pandas dtype doesn't match"""
    df = pd.DataFrame({"category": ["A", "B", "A"], "value": [1, 2, 3]})
    with pytest.raises(ValidationError, match="Column 'category': expected CategoricalDtype"):
        DataFrame[PandasDtypeSchema](df)


class IndexIntSchema(Protocol):
    __index__: int
    value: float


def test_dataframe_with_index_type_validates_correct_index():
    """DataFrame[Schema](df) passes validation for correct index type"""
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=pd.Index([0, 1, 2]))
    result = DataFrame[IndexIntSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_index_type_raises_on_wrong_type():
    """DataFrame[Schema](df) raises error for wrong index type"""
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=pd.Index(["a", "b", "c"]))
    with pytest.raises(ValidationError, match="Index: expected int"):
        DataFrame[IndexIntSchema](df)


class IndexWithNameSchema(Protocol):
    __index__: Annotated[int, "user_id"]
    value: float


def test_dataframe_with_index_name_validates_correct_index():
    """DataFrame[Schema](df) passes validation for correct index name"""
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=pd.Index([0, 1, 2], name="user_id"))
    result = DataFrame[IndexWithNameSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_index_name_raises_on_wrong_name():
    """DataFrame[Schema](df) raises error for wrong index name"""
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=pd.Index([0, 1, 2], name="id"))
    with pytest.raises(ValidationError, match="Index: name expected 'user_id', got 'id'"):
        DataFrame[IndexWithNameSchema](df)


def test_dataframe_with_index_name_raises_on_missing_name():
    """DataFrame[Schema](df) raises error when index name is None"""
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=pd.Index([0, 1, 2]))
    with pytest.raises(ValidationError, match="Index: name expected 'user_id', got None"):
        DataFrame[IndexWithNameSchema](df)


class MultiIndexSchema(Protocol):
    __index__: tuple[str, int]
    value: float


def test_dataframe_with_multiindex_validates_correct_types():
    """DataFrame[Schema](df) passes validation for correct MultiIndex types"""
    df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]},
        index=pd.MultiIndex.from_tuples([("a", 0), ("b", 1), ("c", 2)]),
    )
    result = DataFrame[MultiIndexSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_multiindex_raises_on_wrong_type():
    """DataFrame[Schema](df) raises error for wrong MultiIndex type"""
    df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]},
        index=pd.MultiIndex.from_tuples([(0, 0), (1, 1), (2, 2)]),
    )
    with pytest.raises(ValidationError, match="Index level 0: expected str"):
        DataFrame[MultiIndexSchema](df)


def test_dataframe_with_multiindex_raises_on_single_index():
    """DataFrame[Schema](df) raises error when MultiIndex expected but got single index"""
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=pd.Index([0, 1, 2]))
    with pytest.raises(
        ValidationError, match="Index: expected MultiIndex with 2 levels, got Index"
    ):
        DataFrame[MultiIndexSchema](df)


class MultiIndexWithNamesSchema(Protocol):
    __index__: Annotated[tuple[str, int], ("region", "user_id")]
    value: float


def test_dataframe_with_multiindex_names_validates_correct_names():
    """DataFrame[Schema](df) passes validation for correct MultiIndex names"""
    df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]},
        index=pd.MultiIndex.from_tuples(
            [("a", 0), ("b", 1), ("c", 2)], names=["region", "user_id"]
        ),
    )
    result = DataFrame[MultiIndexWithNamesSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_multiindex_raises_on_wrong_names():
    """DataFrame[Schema](df) raises error for wrong MultiIndex names"""
    df = pd.DataFrame(
        {"value": [1.0, 2.0, 3.0]},
        index=pd.MultiIndex.from_tuples([("a", 0), ("b", 1), ("c", 2)], names=["area", "id"]),
    )
    with pytest.raises(
        ValidationError,
        match="Index: names expected \\('region', 'user_id'\\), got \\('area', 'id'\\)",
    ):
        DataFrame[MultiIndexWithNamesSchema](df)


class IndexWithValidatorSchema(Protocol):
    __index__: Annotated[int, Range(0, 10)]
    value: float


def test_dataframe_with_index_validator_passes_validation():
    """DataFrame[Schema](df) passes validation when index values satisfy validator"""
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=pd.Index([0, 5, 10]))
    result = DataFrame[IndexWithValidatorSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_index_validator_raises_on_invalid_value():
    """DataFrame[Schema](df) raises error when index value violates validator"""
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=pd.Index([0, 5, 15]))
    with pytest.raises(ValidationError, match="values must be in"):
        DataFrame[IndexWithValidatorSchema](df)


class IndexWithNameAndValidatorSchema(Protocol):
    __index__: Annotated[int, "user_id", Range(0, 100), Unique()]
    value: float


def test_dataframe_with_index_name_and_validator_passes():
    """DataFrame[Schema](df) passes validation with both name and validators"""
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=pd.Index([0, 50, 100], name="user_id"))
    result = DataFrame[IndexWithNameAndValidatorSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_index_unique_validator_raises_on_duplicates():
    """DataFrame[Schema](df) raises error when index has duplicate values"""
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=pd.Index([0, 50, 50], name="user_id"))
    with pytest.raises(ValidationError, match="contains duplicate values"):
        DataFrame[IndexWithNameAndValidatorSchema](df)


class IndexFloatInRangeSchema(Protocol):
    __index__: Annotated[float, Range(0, 1)]
    value: float


class IndexStrSchema(Protocol):
    __index__: str
    value: float


class IndexDatetimeSchema(Protocol):
    __index__: datetime
    value: float


class OptionalIndexFloatInRangeSchema(Protocol):
    __index__: Annotated[float | None, Range(0, 1)]
    value: float


@pytest.mark.parametrize(
    "schema, index",
    [
        (IndexFloatInRangeSchema, pd.Index([0.5, float("nan")])),
        (IndexStrSchema, pd.Index(["a", None])),
        (IndexIntSchema, pd.Index([1, None], dtype="Int64")),
        (IndexDatetimeSchema, pd.DatetimeIndex(["2024-01-01", None])),
    ],
)
def test_non_optional_index_raises_on_nulls(schema: type, index: pd.Index):
    df = pd.DataFrame({"value": [1.0, 2.0]}, index=index)
    with pytest.raises(ValidationError, match=r"^Index: is non-optional but contains null values$"):
        DataFrame[schema](df)


def test_optional_index_allows_nulls():
    df = pd.DataFrame({"value": [1.0, 2.0]}, index=pd.Index([0.5, float("nan")]))
    pd.testing.assert_frame_equal(DataFrame[OptionalIndexFloatInRangeSchema](df), df)


def test_single_index_type_on_multiindex_raises_validation_error():
    df = pd.DataFrame(
        {"value": [1.0, 2.0]}, index=pd.MultiIndex.from_arrays([["a", "b"], [0.5, 1.0]])
    )
    with pytest.raises(ValidationError, match=r"^Index: expected float, got object\n"):
        DataFrame[IndexFloatInRangeSchema](df)


def test_non_optional_multiindex_raises_on_nulls_naming_the_level_number():
    df = pd.DataFrame(
        {"value": [1.0, 2.0]}, index=pd.MultiIndex.from_arrays([["a", "b"], [0.5, float("nan")]])
    )

    class Schema(Protocol):
        __index__: tuple[str, float]
        value: float

    with pytest.raises(
        ValidationError, match=r"^Index level 1: is non-optional but contains null values$"
    ):
        DataFrame[Schema](df)


def test_non_optional_multiindex_raises_on_nulls_naming_the_level_name():
    df = pd.DataFrame(
        {"value": [1.0, 2.0]},
        index=pd.MultiIndex.from_arrays([["a", None], [0, 1]], names=["region", "user_id"]),
    )
    with pytest.raises(
        ValidationError,
        match=r"^Index level 0 \('region'\): is non-optional but contains null values$",
    ):
        DataFrame[MultiIndexWithNamesSchema](df)


def test_optional_multiindex_allows_nulls_in_every_level():
    df = pd.DataFrame(
        {"value": [1.0, 2.0]},
        index=pd.MultiIndex.from_arrays([["a", None], [float("nan"), 1.0]]),
    )

    class Schema(Protocol):
        __index__: tuple[str, float] | None
        value: float

    pd.testing.assert_frame_equal(DataFrame[Schema](df), df)


def test_dataframe_ignores_extra_columns_by_default():
    """DataFrame[Schema](df) ignores extra columns by default (strict=False)"""
    df = pd.DataFrame({"a": [1, 2, 3], "extra": ["x", "y", "z"]})
    result = DataFrame[SimpleSchema](df)
    assert isinstance(result, pd.DataFrame)
    assert "extra" in result.columns


def test_dataframe_strict_mode_raises_on_extra_columns():
    """DataFrame[Schema](df, strict=True) raises error when extra columns exist"""
    df = pd.DataFrame({"a": [1, 2, 3], "extra": ["x", "y", "z"]})
    with pytest.raises(ValidationError, match="unexpected columns"):
        DataFrame[SimpleSchema](df, strict=True)


def test_dataframe_strict_mode_passes_with_exact_columns():
    """DataFrame[Schema](df, strict=True) passes when columns exactly match schema"""
    df = pd.DataFrame({"a": [1, 2, 3]})
    result = DataFrame[SimpleSchema](df, strict=True)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_literal_type_validates_correct_values():
    """DataFrame[Schema] with Literal type validates correct values"""
    df = pd.DataFrame(
        {"status": ["pending", "approved", "rejected", "pending"], "priority": [1, 2, 3, 1]}
    )
    result = DataFrame[LiteralSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_literal_type_raises_error_for_invalid_values():
    """DataFrame[Schema] with Literal type raises ValidationError for invalid values"""
    df = pd.DataFrame({"status": ["pending", "invalid", "approved"], "priority": [1, 2, 3]})
    with pytest.raises(ValidationError, match="status"):
        DataFrame[LiteralSchema](df)


def test_dataframe_with_literal_type_raises_error_for_wrong_type():
    """DataFrame[Schema] with Literal type raises ValidationError for wrong type values"""
    df = pd.DataFrame(
        {
            "status": ["pending", "approved", "rejected"],
            "priority": [1, 99, 3],  # 99 is not in Literal[1, 2, 3]
        }
    )
    with pytest.raises(ValidationError, match="priority"):
        DataFrame[LiteralSchema](df)


class OptionalLiteralSchema(Protocol):
    status: Optional[Literal["pending", "approved"]]


class LiteralWithNoneSchema(Protocol):
    status: Literal["pending", None]


def test_dataframe_optional_literal_accepts_null_values():
    """An Optional Literal column accepts nulls alongside allowed values"""
    df = pd.DataFrame({"status": ["pending", None, "approved"]})
    DataFrame[OptionalLiteralSchema](df)


def test_dataframe_optional_literal_accepts_all_null_column():
    """An Optional Literal column accepts a column holding only nulls"""
    df = pd.DataFrame({"status": [None, None]})
    DataFrame[OptionalLiteralSchema](df)


def test_dataframe_optional_literal_rejects_invalid_values():
    """An Optional Literal column still rejects values outside the Literal"""
    df = pd.DataFrame({"status": ["pending", None, "invalid"]})
    with pytest.raises(ValidationError, match="expected one of"):
        DataFrame[OptionalLiteralSchema](df)


def test_dataframe_non_optional_literal_rejects_null_values():
    """A non-optional Literal column reports nulls as a non-optional error"""
    df = pd.DataFrame({"status": ["pending", None], "priority": [1, 2]})
    with pytest.raises(
        ValidationError, match="Column 'status': is non-optional but contains null values"
    ):
        DataFrame[LiteralSchema](df)


def test_dataframe_literal_with_none_accepts_null_values():
    """A Literal listing None accepts nulls without Optional"""
    df = pd.DataFrame({"status": ["pending", None]})
    DataFrame[LiteralWithNoneSchema](df)


def test_dataframe_with_notrequired_missing_column():
    """DataFrame[Schema] with NotRequired passes when optional column is missing"""
    df = pd.DataFrame({"user_id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"]})
    result = DataFrame[NotRequiredSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_notrequired_present_and_valid():
    """DataFrame[Schema] with NotRequired validates type when column is present"""
    df = pd.DataFrame(
        {
            "user_id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 30, 35],
        }
    )
    result = DataFrame[NotRequiredSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_notrequired_present_and_invalid():
    """DataFrame[Schema] with NotRequired raises error when column present but wrong type"""
    df = pd.DataFrame(
        {
            "user_id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "age": ["25", "30", "35"],  # str instead of int
        }
    )
    with pytest.raises(ValidationError, match="age"):
        DataFrame[NotRequiredSchema](df)


def test_dataframe_with_notrequired_optional_combination():
    """DataFrame[Schema] with NotRequired[Optional[T]] allows None when column is present"""
    df = pd.DataFrame(
        {
            "user_id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "email": ["alice@example.com", None, "charlie@example.com"],
        }
    )
    result = DataFrame[NotRequiredSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_empty_creates_empty_dataframe_with_basic_types():
    """DataFrame.make_empty() creates an empty DataFrame with basic types"""
    result = DataFrame[MultiTypeSchema].make_empty()

    expected = pd.DataFrame(
        {
            "int_col": pd.Series([], dtype="int64"),
            "float_col": pd.Series([], dtype="float64"),
            "str_col": pd.Series([], dtype="object"),
            "bool_col": pd.Series([], dtype="bool"),
        }
    )
    pd.testing.assert_frame_equal(result, expected)


class DayColumns(Protocol):
    day: date
    maybe_day: date | None


def test_empty_gives_a_date_column_the_dtype_of_date_objects():
    """A date column holds datetime.date objects, which compare with dates"""
    result = DataFrame[DayColumns].make_empty()

    expected = pd.DataFrame(
        {"day": pd.Series([], dtype="object"), "maybe_day": pd.Series([], dtype="object")}
    )
    pd.testing.assert_frame_equal(result, expected)
    assert (result["day"] < date(2024, 1, 1)).empty


def test_date_column_accepts_datetime64_and_date_objects():
    DataFrame[DayColumns](
        pd.DataFrame({"day": pd.to_datetime(["2024-01-01"]), "maybe_day": [date(2024, 1, 1)]})
    )


def test_empty_creates_empty_dataframe_with_optional_types():
    """DataFrame.make_empty() creates an empty DataFrame with Optional types"""
    result = DataFrame[OptionalSchema].make_empty()

    expected = pd.DataFrame(
        {
            "user_id": pd.Series([], dtype="int64"),
            "email": pd.Series([], dtype="object"),
            "age": pd.Series([], dtype="Int64"),
        }
    )
    pd.testing.assert_frame_equal(result, expected)


def test_make_empty_uses_nullable_integers_for_optional_int_columns():
    class Schema(Protocol):
        required: int
        optional: int | None
        explicit: pd.Int32Dtype | None
        mixed: int | str | None

    result = DataFrame[Schema].make_empty()

    assert result.dtypes.to_dict() == {
        "required": "int64",
        "optional": pd.Int64Dtype(),
        "explicit": pd.Int32Dtype(),
        "mixed": "int64",
    }


def test_empty_creates_empty_dataframe_with_notrequired_types():
    """DataFrame.make_empty() creates an empty DataFrame including NotRequired columns"""
    result = DataFrame[NotRequiredSchema].make_empty()

    # NotRequired columns should be included in the empty DataFrame
    expected = pd.DataFrame(
        {
            "user_id": pd.Series([], dtype="int64"),
            "name": pd.Series([], dtype="object"),
            "age": pd.Series([], dtype="int64"),
            "email": pd.Series([], dtype="object"),
        }
    )
    pd.testing.assert_frame_equal(result, expected)


def test_empty_creates_empty_dataframe_with_literal_types():
    """DataFrame.make_empty() creates an empty DataFrame with Literal types (using base type)"""
    result = DataFrame[LiteralSchema].make_empty()

    expected = pd.DataFrame(
        {
            "status": pd.Series([], dtype="object"),  # Literal["a", "b"] -> str -> object
            "priority": pd.Series([], dtype="int64"),  # Literal[1, 2, 3] -> int -> int64
        }
    )
    pd.testing.assert_frame_equal(result, expected)


def test_empty_creates_empty_dataframe_with_annotated_types():
    """DataFrame.make_empty() creates an empty DataFrame with Annotated types (using base type)"""

    class AnnotatedSchema(Protocol):
        age: Annotated[int, Range(0, 150)]
        score: Annotated[float, Unique()]

    result = DataFrame[AnnotatedSchema].make_empty()

    expected = pd.DataFrame(
        {
            "age": pd.Series([], dtype="int64"),
            "score": pd.Series([], dtype="float64"),
        }
    )
    pd.testing.assert_frame_equal(result, expected)


def test_empty_creates_empty_dataframe_with_datetime_types():
    """DataFrame.make_empty() creates an empty DataFrame with datetime types"""
    result = DataFrame[DatetimeSchema].make_empty()

    expected = pd.DataFrame(
        {
            "created_at": pd.Series([], dtype="datetime64[ns]"),
            "event_date": pd.Series([], dtype="object"),
            "duration": pd.Series([], dtype="timedelta64[ns]"),
        }
    )
    pd.testing.assert_frame_equal(result, expected)


def test_datetime_schema_date_column():
    """DataFrame[DateSchema] correctly validates date column"""
    df = pd.DataFrame(
        {
            "event_date": [
                date(2024, 1, 1),
                pd.to_datetime("2024-01-02").date(),
                datetime(2024, 1, 3),  # datetime is acceptable as date
            ],
        }
    )
    result = DataFrame[DateSchema](df)
    assert isinstance(result, pd.DataFrame)


def test_datetime_schema_date_column_nullable():
    """DataFrame[NullableDateSchema] correctly validates nullable date column"""
    df = pd.DataFrame(
        {
            "event_date": [
                date(2024, 1, 1),
                None,  # Nullable date accepts None
                pd.NaT,  # Nullable date accepts pd.NaT
            ],
        }
    )
    result = DataFrame[NullableDateSchema](df)
    assert isinstance(result, pd.DataFrame)


def test_empty_creates_empty_dataframe_with_index_name():
    """DataFrame.make_empty() creates an empty DataFrame with index name"""
    result = DataFrame[IndexWithNameSchema].make_empty()

    assert result.index.name == "user_id"
    assert len(result) == 0
    assert "value" in result.columns


@pytest.mark.parametrize(
    ("index_type", "dtype"),
    [
        (int, "int64"),
        (float, "float64"),
        (str, "object"),
        (bool, "bool"),
        (datetime, "datetime64[ns]"),
        (date, "object"),
        (timedelta, "timedelta64[ns]"),
        (Optional[int], "int64"),
        (Annotated[str, "user_id"], "object"),
        (Annotated[float, Range(0, 1)], "float64"),
    ],
)
def test_make_empty_gives_the_index_its_declared_dtype(index_type: Any, dtype: str):
    """DataFrame.make_empty() gives the index the dtype of its declared type, so it validates"""

    # Written functionally, as annotations here are strings that cannot name a local
    Schema = TypedDict("Schema", {"__index__": index_type, "value": int})  # pyright: ignore[reportInvalidTypeForm]

    result = DataFrame[Schema].make_empty()

    assert result.index.dtype == dtype


def test_empty_creates_empty_dataframe_with_multiindex_names():
    """DataFrame.make_empty() creates an empty DataFrame with MultiIndex names"""
    result = DataFrame[MultiIndexWithNamesSchema].make_empty()

    assert isinstance(result.index, pd.MultiIndex)
    assert result.index.names == ["region", "user_id"]
    assert len(result) == 0
    assert "value" in result.columns


@pytest.mark.parametrize("index_type", [tuple[str, int], Optional[tuple[str, int]]])
def test_make_empty_creates_an_unnamed_multiindex(index_type: Any):
    """DataFrame.make_empty() creates a MultiIndex for a tuple index declared without names"""
    Schema = TypedDict("Schema", {"__index__": index_type, "value": int})  # pyright: ignore[reportInvalidTypeForm]

    result = DataFrame[Schema].make_empty()

    assert isinstance(result.index, pd.MultiIndex)
    assert result.index.names == [None, None]
    assert list(result.index.dtypes) == ["object", "int64"]


class AnyTypeSchema(Protocol):
    any_col: Any
    user_id: int


def test_dataframe_with_any_type_accepts_various_types():
    """DataFrame[Schema] with Any type accepts columns with various types of values"""
    df = pd.DataFrame(
        {
            "any_col": [1, "string", 3.14, True, False],
            "user_id": [1, 2, 3, 4, 5],
        }
    )
    result = DataFrame[AnyTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_any_type_accepts_int_column():
    """DataFrame[Schema] with Any type accepts int column"""
    df = pd.DataFrame(
        {
            "any_col": [1, 2, 3],
            "user_id": [1, 2, 3],
        }
    )
    result = DataFrame[AnyTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_any_type_accepts_str_column():
    """DataFrame[Schema] with Any type accepts str column"""
    df = pd.DataFrame(
        {
            "any_col": ["a", "b", "c"],
            "user_id": [1, 2, 3],
        }
    )
    result = DataFrame[AnyTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


class UnionTypeSchema(Protocol):
    code: Union[int, str]
    value: float


class UnionMultiTypeSchema(Protocol):
    mixed: Union[int, str, float]
    value: int


class UnionWithNoneSchema(Protocol):
    code: Union[int, str, None]
    name: str


# PEP 604 Union operator (str | int) test schemas
class Pep604UnionTypeSchema(Protocol):
    code: str | int
    value: float


class Pep604UnionMultiTypeSchema(Protocol):
    mixed: int | str | float
    value: int


class Pep604UnionWithNoneSchema(Protocol):
    code: int | str | None
    name: str


def test_dataframe_with_union_type_accepts_int():
    """DataFrame[Schema] with Union[int, str] accepts int values"""
    df = pd.DataFrame({"code": [1, 2, 3], "value": [1.0, 2.0, 3.0]})
    result = DataFrame[UnionTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_union_type_accepts_str():
    """DataFrame[Schema] with Union[int, str] accepts str values"""
    df = pd.DataFrame({"code": ["A", "B", "C"], "value": [1.0, 2.0, 3.0]})
    result = DataFrame[UnionTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_union_type_accepts_mixed():
    """DataFrame[Schema] with Union[int, str] accepts mixed int/str values"""
    df = pd.DataFrame({"code": [1, "B", 3, "D"], "value": [1.0, 2.0, 3.0, 4.0]})
    result = DataFrame[UnionTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_union_type_raises_on_wrong_type():
    """DataFrame[Schema] with Union[int, str] raises error for invalid type"""
    df = pd.DataFrame({"code": [1, 2.5, 3], "value": [1.0, 2.0, 3.0]})
    with pytest.raises(ValidationError, match="Column 'code': expected int \\| str"):
        DataFrame[UnionTypeSchema](df)


def test_dataframe_with_union_multi_type_accepts_all_types():
    """DataFrame[Schema] with Union[int, str, float] accepts all union types"""
    df = pd.DataFrame({"mixed": [1, "text", 3.14, 42], "value": [1, 2, 3, 4]})
    result = DataFrame[UnionMultiTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_union_and_none_accepts_none():
    """DataFrame[Schema] with Union[int, str, None] accepts None values"""
    df = pd.DataFrame({"code": [1, "B", None, 4], "name": ["a", "b", "c", "d"]})
    result = DataFrame[UnionWithNoneSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_union_and_none_accepts_mixed():
    """DataFrame[Schema] with Union[int, str, None] accepts mixed values"""
    df = pd.DataFrame({"code": [1, None, "C"], "name": ["a", "b", "c"]})
    result = DataFrame[UnionWithNoneSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_union_and_none_raises_on_invalid_type():
    """DataFrame[Schema] with Union[int, str, None] raises error for invalid type"""
    df = pd.DataFrame({"code": [1, "B", 3.14], "name": ["a", "b", "c"]})
    with pytest.raises(ValidationError, match="Column 'code': expected int \\| str"):
        DataFrame[UnionWithNoneSchema](df)


def test_empty_creates_empty_dataframe_with_union_types():
    """DataFrame.make_empty() creates an empty DataFrame with Union types"""
    result = DataFrame[UnionTypeSchema].make_empty()

    expected = pd.DataFrame(
        {
            "code": pd.Series([], dtype="int64"),  # Use first type in Union
            "value": pd.Series([], dtype="float64"),
        }
    )
    pd.testing.assert_frame_equal(result, expected)


# PEP 604 Union operator (str | int) tests
def test_dataframe_with_pep604_union_type_accepts_int():
    """DataFrame[Schema] with str | int accepts int values"""
    df = pd.DataFrame({"code": [1, 2, 3], "value": [1.0, 2.0, 3.0]})
    result = DataFrame[Pep604UnionTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_pep604_union_type_accepts_str():
    """DataFrame[Schema] with str | int accepts str values"""
    df = pd.DataFrame({"code": ["A", "B", "C"], "value": [1.0, 2.0, 3.0]})
    result = DataFrame[Pep604UnionTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_pep604_union_type_accepts_mixed():
    """DataFrame[Schema] with str | int accepts mixed int/str values"""
    df = pd.DataFrame({"code": [1, "B", 3, "D"], "value": [1.0, 2.0, 3.0, 4.0]})
    result = DataFrame[Pep604UnionTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_pep604_union_type_raises_on_wrong_type():
    """DataFrame[Schema] with str | int raises error for invalid type"""
    df = pd.DataFrame({"code": [1, 2.5, 3], "value": [1.0, 2.0, 3.0]})
    with pytest.raises(ValidationError, match="Column 'code': expected str \\| int"):
        DataFrame[Pep604UnionTypeSchema](df)


def test_dataframe_with_pep604_union_multi_type_accepts_all_types():
    """DataFrame[Schema] with int | str | float accepts all union types"""
    df = pd.DataFrame({"mixed": [1, "text", 3.14, 42], "value": [1, 2, 3, 4]})
    result = DataFrame[Pep604UnionMultiTypeSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_pep604_union_and_none_accepts_none():
    """DataFrame[Schema] with int | str | None accepts None values"""
    df = pd.DataFrame({"code": [1, "B", None, 4], "name": ["a", "b", "c", "d"]})
    result = DataFrame[Pep604UnionWithNoneSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_pep604_union_and_none_accepts_mixed():
    """DataFrame[Schema] with int | str | None accepts mixed values"""
    df = pd.DataFrame({"code": [1, None, "C"], "name": ["a", "b", "c"]})
    result = DataFrame[Pep604UnionWithNoneSchema](df)
    assert isinstance(result, pd.DataFrame)
    pd.testing.assert_frame_equal(result, df)


def test_dataframe_with_pep604_union_and_none_raises_on_invalid_type():
    """DataFrame[Schema] with int | str | None raises error for invalid type"""
    df = pd.DataFrame({"code": [1, "B", 3.14], "name": ["a", "b", "c"]})
    with pytest.raises(ValidationError, match="Column 'code': expected int \\| str"):
        DataFrame[Pep604UnionWithNoneSchema](df)


def test_empty_creates_empty_dataframe_with_pep604_union_types():
    """DataFrame.make_empty() creates an empty DataFrame with PEP 604 Union types"""
    result = DataFrame[Pep604UnionTypeSchema].make_empty()

    expected = pd.DataFrame(
        {
            "code": pd.Series([], dtype="object"),  # Use first type in Union
            "value": pd.Series([], dtype="float64"),
        }
    )
    pd.testing.assert_frame_equal(result, expected)


class ArrowDateSchema(Protocol):
    v: date


class ArrowDatetimeSchema(Protocol):
    v: datetime


class ArrowTimedeltaSchema(Protocol):
    v: timedelta


class ArrowOptionalDateSchema(Protocol):
    v: Optional[date]


class ArrowOptionalDatetimeSchema(Protocol):
    v: Optional[datetime]


class ArrowOptionalTimedeltaSchema(Protocol):
    v: Optional[timedelta]


class ArrowIndexDateSchema(Protocol):
    __index__: date


class ArrowIndexDatetimeSchema(Protocol):
    __index__: datetime


class ArrowIndexTimedeltaSchema(Protocol):
    __index__: timedelta


ARROW_TEMPORAL_SCHEMAS: dict[type, tuple[type, type, type]] = {
    date: (ArrowDateSchema, ArrowOptionalDateSchema, ArrowIndexDateSchema),
    datetime: (ArrowDatetimeSchema, ArrowOptionalDatetimeSchema, ArrowIndexDatetimeSchema),
    timedelta: (ArrowTimedeltaSchema, ArrowOptionalTimedeltaSchema, ArrowIndexTimedeltaSchema),
}


def _arrow_temporal_dtype(arrow_type: str) -> Any:
    pa = pytest.importorskip("pyarrow")
    if not hasattr(pd, "ArrowDtype"):
        pytest.skip("pd.ArrowDtype requires pandas 1.5+")
    return pd.ArrowDtype(
        {
            "date32": pa.date32(),
            "date64": pa.date64(),
            "timestamp": pa.timestamp("us"),
            "timestamp_tz": pa.timestamp("us", tz="UTC"),
            "time64": pa.time64("us"),
            "duration": pa.duration("us"),
        }[arrow_type]
    )


@pytest.mark.parametrize(
    "expected_type, arrow_type, value",
    [
        pytest.param(date, "date32", date(2021, 1, 1), id="date-date32"),
        pytest.param(date, "date64", date(2021, 1, 1), id="date-date64"),
        # Matches numpy columns, where date accepts datetime64
        pytest.param(date, "timestamp", datetime(2021, 1, 1), id="date-timestamp"),
        pytest.param(datetime, "timestamp", datetime(2021, 1, 1), id="datetime-timestamp"),
        pytest.param(
            datetime,
            "timestamp_tz",
            datetime(2021, 1, 1, tzinfo=UTC),
            id="datetime-timestamp-tz",
        ),
        pytest.param(timedelta, "duration", timedelta(seconds=1), id="timedelta-duration"),
    ],
)
def test_temporal_type_accepts_pyarrow_column(
    expected_type: type, arrow_type: str, value: Any
) -> None:
    """pyarrow-backed temporal columns pass the matching type check, as polars temporal dtypes do"""
    dtype = _arrow_temporal_dtype(arrow_type)
    schema, optional_schema, index_schema = ARROW_TEMPORAL_SCHEMAS[expected_type]

    DataFrame[schema](pd.DataFrame({"v": pd.array([value], dtype=dtype)}))
    DataFrame[optional_schema](pd.DataFrame({"v": pd.array([value, None], dtype=dtype)}))
    DataFrame[index_schema](pd.DataFrame({"v": [1]}, index=pd.Index([value], dtype=dtype)))


@pytest.mark.parametrize(
    "expected_type, arrow_type, value",
    [
        # Date values are not datetimes, which polars agrees with by rejecting Date for datetime
        pytest.param(datetime, "date32", date(2021, 1, 1), id="datetime-date32"),
        pytest.param(timedelta, "timestamp", datetime(2021, 1, 1), id="timedelta-timestamp"),
        pytest.param(date, "duration", timedelta(seconds=1), id="date-duration"),
        pytest.param(date, "time64", time(12), id="date-time64"),
        pytest.param(datetime, "time64", time(12), id="datetime-time64"),
    ],
)
def test_temporal_type_rejects_mismatched_pyarrow_column(
    expected_type: type, arrow_type: str, value: Any
) -> None:
    """Only the pyarrow temporal types matching the annotation are accepted"""
    dtype = _arrow_temporal_dtype(arrow_type)
    schema = ARROW_TEMPORAL_SCHEMAS[expected_type][0]

    with pytest.raises(ValidationError, match=f"Column 'v': expected {expected_type.__name__}"):
        DataFrame[schema](pd.DataFrame({"v": pd.array([value], dtype=dtype)}))


class _StructField(TypedDict):
    x: int


@pytest.mark.parametrize(
    "annotation",
    [
        int,
        Any,
        Literal[1, 2],
        Union[int, str],
        Annotated[int, Range(0, 10)],
        Optional[int],
        NotRequiredColumn[int],
        pd.Int64Dtype,
        _StructField,
    ],
)
def test_dataframe_rejects_duplicated_schema_column(annotation: Any):
    """A schema column held by several DataFrame columns is ambiguous to validate"""
    schema = type("Schema", (cast(type, Protocol),), {"__annotations__": {"a": annotation}})
    df = pd.DataFrame([[1, 2, 3]], columns=pd.Index(["a", "a", "b"]))

    with pytest.raises(
        ValidationError, match=r"^Column 'a': is duplicated \(2 columns have this name\)$"
    ):
        DataFrame[schema](df)


class SimpleBSchema(Protocol):
    b: int


def test_dataframe_ignores_duplicated_column_outside_schema():
    df = pd.DataFrame([[1, 2, 3]], columns=pd.Index(["a", "a", "b"]))

    result = DataFrame[SimpleBSchema](df)

    pd.testing.assert_frame_equal(result, df)


def test_dataframe_strict_rejects_duplicated_column_outside_schema():
    df = pd.DataFrame([[1, 2, 3]], columns=pd.Index(["a", "a", "b"]))

    with pytest.raises(ValidationError, match=r"^Strict mode: unexpected columns \['a'\]$"):
        DataFrame[SimpleBSchema](df, strict=True)


class SourcedEvent(Protocol):
    event_id: int
    source: ClassVar[str]


def test_class_variable_is_not_a_column():
    """As in a dataclass schema, a ClassVar of a Protocol is no column"""
    DataFrame[SourcedEvent](pd.DataFrame({"event_id": [1]}))
    with pytest.raises(ValidationError, match=r"unexpected columns \['source'\]"):
        DataFrame[SourcedEvent](pd.DataFrame({"event_id": [1], "source": ["web"]}), strict=True)


class ReadOnlyScore(Protocol):
    @property
    def score(self) -> int: ...

    name: str


def test_property_is_a_read_only_column():
    """A property is part of the Protocol for type checkers, so it is a column too"""
    DataFrame[ReadOnlyScore](pd.DataFrame({"score": [1], "name": ["a"]}))
    with pytest.raises(ValidationError, match="score"):
        DataFrame[ReadOnlyScore](pd.DataFrame({"name": ["a"]}))
    with pytest.raises(ValidationError, match="score"):
        DataFrame[ReadOnlyScore](pd.DataFrame({"score": ["high"], "name": ["a"]}))


def test_property_column_keeps_validators_of_its_return_annotation():
    class Schema(Protocol):
        @property
        def score(self) -> Annotated[int, Ge(0)]: ...

    DataFrame[Schema](pd.DataFrame({"score": [0]}))
    with pytest.raises(ValidationError, match="score"):
        DataFrame[Schema](pd.DataFrame({"score": [-1]}))


def test_property_column_may_be_missing_with_not_required_column():
    class Schema(Protocol):
        @property
        def score(self) -> NotRequiredColumn[int]: ...

    DataFrame[Schema](pd.DataFrame({"other": [1]}))


def test_property_without_return_annotation_is_rejected():
    class Schema(Protocol):
        @property
        def score(self): ...

    with pytest.raises(ValidationError, match="score.*return annotation"):
        DataFrame[Schema](pd.DataFrame({"score": [1]}))


def test_property_with_setter_is_rejected():
    class Schema(Protocol):
        @property
        def score(self) -> int: ...

        @score.setter
        def score(self, value: int) -> None: ...

    with pytest.raises(ValidationError, match="score.*setter"):
        DataFrame[Schema](pd.DataFrame({"score": [1]}))


class ReadOnlyBase(Protocol):
    @property
    def score(self) -> float: ...


# Type checkers reject both overrides, but the runtime still has to pick one declaration
class MutableOverride(ReadOnlyBase, Protocol):
    score: int  # pyright: ignore[reportIncompatibleMethodOverride]


class MutableBase(Protocol):
    score: float


class ReadOnlyOverride(MutableBase, Protocol):
    @property
    def score(self) -> int: ...  # pyright: ignore[reportIncompatibleVariableOverride]


@pytest.mark.parametrize("schema", [MutableOverride, ReadOnlyOverride])
def test_subclass_declaration_of_a_column_wins(schema: type):
    with pytest.raises(ValidationError, match="score"):
        DataFrame[schema](pd.DataFrame({"score": [1.5]}))


def test_property_of_a_dataclass_is_not_a_column():
    """A dataclass property is computed from the fields, not stored in a column"""

    @dataclass
    class Schema:
        a: int

        @property
        def doubled(self) -> int:
            return self.a * 2

    DataFrame[Schema](pd.DataFrame({"a": [1]}))


class MethodSchema(Protocol):
    score: int

    def doubled(self) -> int: ...


class CachedPropertySchema(Protocol):
    @cached_property
    def score(self) -> int: ...


class ClassMethodSchema(Protocol):
    score: int

    @classmethod
    def build(cls) -> int: ...


class StaticMethodSchema(Protocol):
    score: int

    @staticmethod
    def build() -> int: ...


class AssignedSchema(Protocol):
    score: int
    unit = "points"


class NestedClassSchema(Protocol):
    score: int

    class Config:
        strict = True


@pytest.mark.parametrize(
    ("schema", "member", "kind"),
    [
        pytest.param(MethodSchema, "doubled", "a method", id="method"),
        pytest.param(CachedPropertySchema, "score", "a cached_property", id="cached_property"),
        pytest.param(ClassMethodSchema, "build", "a classmethod", id="classmethod"),
        pytest.param(StaticMethodSchema, "build", "a staticmethod", id="staticmethod"),
        pytest.param(
            AssignedSchema, "unit", "an attribute without an annotation", id="unannotated"
        ),
        pytest.param(NestedClassSchema, "Config", "a class", id="class"),
    ],
)
def test_protocol_member_that_is_no_annotation_or_property_is_rejected(
    schema: type, member: str, kind: str
):
    """Type checkers require such a member, but no column can provide it"""
    message = rf"Column '{member}': member '{member}' is {kind}, .*annotation or a property"
    with pytest.raises(ValidationError, match=message):
        DataFrame[schema](pd.DataFrame({"score": [1]}))


@pytest.mark.parametrize("schema", [MethodSchema, ClassMethodSchema, NestedClassSchema])
def test_error_tells_where_helpers_go(schema: type):
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[schema](pd.DataFrame({"score": [1]}))

    assert str(exc_info.value).endswith(
        "declare columns with an annotation or a property, and put helpers outside the "
        "schema: in a module-level function, or in a subclass that is not a Protocol"
    )


def test_error_tells_how_to_declare_a_constant():
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AssignedSchema](pd.DataFrame({"score": [1]}))

    assert str(exc_info.value) == (
        "Column 'unit': member 'unit' is an attribute without an annotation, which cannot be a "
        "column; declare columns with an annotation or a property, and constants with ClassVar"
    )


class ScoreColumns(Protocol):
    user_id: int

    @property
    def score(self) -> float: ...


class ScoresWithHelpers(ScoreColumns):
    """Helpers on a subclass that is not a Protocol, as the error suggests"""

    @classmethod
    def example(cls) -> pd.DataFrame:
        return pd.DataFrame({"user_id": [1], "score": [0.5]})

    @property
    def doubled(self) -> float:
        return 2.0


def test_subclass_that_is_no_protocol_keeps_the_columns_of_its_protocol():
    DataFrame[ScoresWithHelpers](ScoresWithHelpers.example())
    with pytest.raises(ValidationError, match="Column 'score': missing"):
        DataFrame[ScoresWithHelpers](pd.DataFrame({"user_id": [1]}))
    assert list(DataFrame[ScoresWithHelpers].make_empty().columns) == ["user_id", "score"]


class ScoresOverridingTheProperty(ScoreColumns):
    @property
    def score(self) -> float:
        return 1.0


def test_subclass_that_is_no_protocol_keeps_a_property_column_it_overrides():
    # DataFrame[ScoresOverridingTheProperty] passes where DataFrame[ScoreColumns] is expected
    with pytest.raises(ValidationError, match="Column 'score': missing"):
        DataFrame[ScoresOverridingTheProperty](pd.DataFrame({"user_id": [1]}))


class MethodBase(Protocol):
    def doubled(self) -> int: ...


class InheritedMethodSchema(MethodBase, Protocol):
    score: int


def test_protocol_member_of_a_base_protocol_is_rejected():
    with pytest.raises(ValidationError, match="doubled"):
        DataFrame[InheritedMethodSchema](pd.DataFrame({"score": [1]}))


# Type checkers reject these overrides, but they read the member as the subclass declares it
class MethodOverridesColumn(MutableBase, Protocol):
    def score(self) -> float: ...  # pyright: ignore[reportIncompatibleVariableOverride]


class MethodOverridesProperty(ReadOnlyBase, Protocol):
    def score(self) -> float: ...  # pyright: ignore[reportIncompatibleMethodOverride]


class CachedPropertyOverridesColumn(MutableBase, Protocol):
    @cached_property
    def score(self) -> float: ...  # pyright: ignore[reportIncompatibleVariableOverride]


@pytest.mark.parametrize(
    "schema", [MethodOverridesColumn, MethodOverridesProperty, CachedPropertyOverridesColumn]
)
def test_subclass_member_that_is_no_column_overrides_a_column(schema: type):
    with pytest.raises(ValidationError, match="member 'score'"):
        DataFrame[schema](pd.DataFrame({"score": [1.5]}))


def test_dunder_members_of_a_protocol_are_allowed():
    class Schema(Protocol):
        score: int

        def __repr__(self) -> str: ...

    DataFrame[Schema](pd.DataFrame({"score": [1]}))


def test_methods_of_a_dataclass_schema_are_allowed():
    @dataclass
    class Schema:
        score: int

        def doubled(self) -> int:
            return self.score * 2

        @cached_property
        def tripled(self) -> int:
            return self.score * 3

    DataFrame[Schema](pd.DataFrame({"score": [1]}))


class DtypeClassColumns(Protocol):
    value: pd.Int64Dtype


class DtypeInstanceColumns(Protocol):
    value: pd.Int64Dtype()  # type: ignore[valid-type]


class OptionalDtypeClassColumns(Protocol):
    value: Optional[pd.Int64Dtype]


class OptionalDtypeInstanceColumns(Protocol):
    value: Optional[pd.Int64Dtype()]  # type: ignore[valid-type]


@pytest.mark.parametrize("schema", [DtypeClassColumns, DtypeInstanceColumns])
def test_non_optional_dtype_column_rejects_nulls(schema: type):
    """A dtype annotation says nothing about nulls, so Optional decides as for other columns"""
    df = pd.DataFrame({"value": pd.array([1, None, 3], dtype="Int64")})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[schema](df)

    assert str(exc_info.value) == "Column 'value': is non-optional but contains null values"


@pytest.mark.parametrize("schema", [OptionalDtypeClassColumns, OptionalDtypeInstanceColumns])
def test_optional_dtype_column_accepts_nulls(schema: type):
    df = pd.DataFrame({"value": pd.array([1, None, 3], dtype="Int64")})

    pd.testing.assert_frame_equal(pd.DataFrame(DataFrame[schema](df)), df)


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(pd.Series(pd.Categorical(["a", None])), id="category"),
        pytest.param(pd.Series(pd.array(["a", None], dtype=pd.StringDtype())), id="string"),
        pytest.param(pd.Series(pd.to_datetime(["2024-01-01", None]).tz_localize("UTC")), id="tz"),
    ],
)
def test_non_optional_dtype_class_column_rejects_nulls_of_any_dtype(values: pd.Series):
    dtype_class = type(values.dtype)
    schema = type("Schema", (cast(type, Protocol),), {"__annotations__": {"a": dtype_class}})

    with pytest.raises(ValidationError, match="is non-optional but contains null values"):
        DataFrame[schema](pd.DataFrame({"a": values}))
