"""Tests for the integer width and time zone markers on the pandas backend."""

import re
from datetime import datetime
from typing import Annotated, Any, Protocol

import pandas as pd
import pyarrow as pa
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame
from pavise.types import (
    AwareDatetime,
    Bits,
    Int8,
    Int16,
    Int32,
    Int64,
    NaiveDatetime,
)
from pavise.validators import Ge


def _frame(dtype: Any, values: list[Any] | None = None) -> pd.DataFrame:
    return pd.DataFrame({"a": pd.Series([1, 2] if values is None else values, dtype=dtype)})


def _schema(annotation: Any) -> type:
    bases: tuple[Any, ...] = (Protocol,)
    return type("S", bases, {"__annotations__": {"a": annotation}})


WIDTHS = [(Int8, 8), (Int16, 16), (Int32, 32), (Int64, 64)]


@pytest.mark.parametrize("alias, bits", WIDTHS)
@pytest.mark.parametrize(
    "dtype", ["int{}", "Int{}", "int{}[pyarrow]"], ids=["numpy", "masked", "arrow"]
)
def test_integer_width_accepts_signed_integers_of_its_width(alias: Any, bits: int, dtype: str):
    df = _frame(dtype.format(bits))

    assert len(DataFrame[_schema(alias)](df)) == 2


def test_alias_is_the_width_marker_on_int():
    assert Int32 == Annotated[int, Bits(32)]


@pytest.mark.parametrize("dtype", ["int32", "Int32", "uint64", "UInt64", "int32[pyarrow]"])
def test_int64_rejects_integers_of_another_width_or_unsigned(dtype: str):
    with pytest.raises(
        ValidationError,
        match=f"^Column 'a': expected int \\(Bits\\(64\\)\\), got {re.escape(dtype)}$",
    ) as e:
        DataFrame[_schema(Int64)](_frame(dtype))

    assert e.value.check == "dtype"


def test_width_is_checked_after_the_type():
    with pytest.raises(ValidationError, match=r"^Column 'a': expected int, got float64"):
        DataFrame[_schema(Int64)](_frame("float64", [1.5, 2.5]))


def test_optional_width_accepts_nulls_in_a_masked_dtype():
    df = _frame("Int32", [1, None])

    assert len(DataFrame[_schema(Int32 | None)](df)) == 2


def test_required_width_rejects_nulls():
    with pytest.raises(ValidationError, match="^Column 'a': is non-optional but contains null"):
        DataFrame[_schema(Int32)](_frame("Int32", [1, None]))


def test_untyped_all_null_column_passes_an_optional_width_with_its_validators():
    df = pd.DataFrame({"a": [None, None]})

    assert len(DataFrame[_schema(Annotated[Int32 | None, Ge(0)])](df)) == 2


def test_validators_apply_to_a_column_of_the_width():
    with pytest.raises(ValidationError, match="^Column 'a': values must be >= 0"):
        DataFrame[_schema(Annotated[Int32, Ge(0)])](_frame("int32", [1, -1]))


NAIVE = [datetime(2024, 1, 1), datetime(2024, 1, 2)]


@pytest.mark.parametrize(
    "dtype",
    ["datetime64[ns]", "datetime64[us]", pd.ArrowDtype(pa.timestamp("ms"))],
    ids=str,
)
def test_naive_datetime_accepts_a_naive_datetime_of_any_unit(dtype: Any):
    assert len(DataFrame[_schema(NaiveDatetime)](_frame(dtype, NAIVE))) == 2


@pytest.mark.parametrize(
    "dtype",
    [pd.DatetimeTZDtype("ns", "UTC"), pd.ArrowDtype(pa.timestamp("us", "Asia/Tokyo"))],
    ids=str,
)
def test_naive_datetime_rejects_a_time_zone(dtype: Any):
    df = pd.DataFrame({"a": pd.Series(NAIVE).dt.tz_localize("UTC").astype(dtype)})

    with pytest.raises(
        ValidationError,
        match=f"^Column 'a': expected datetime \\(Naive\\(\\)\\), got {re.escape(str(dtype))}$",
    ):
        DataFrame[_schema(NaiveDatetime)](df)


@pytest.mark.parametrize(
    "dtype",
    [pd.DatetimeTZDtype("ns", "UTC"), pd.DatetimeTZDtype("us", "Asia/Tokyo")],
    ids=str,
)
def test_aware_datetime_accepts_any_time_zone(dtype: Any):
    df = pd.DataFrame({"a": pd.Series(NAIVE).dt.tz_localize("UTC").astype(dtype)})

    assert len(DataFrame[_schema(AwareDatetime)](df)) == 2


def test_aware_datetime_rejects_a_naive_datetime():
    with pytest.raises(
        ValidationError,
        match=r"^Column 'a': expected datetime \(Aware\(\)\), got datetime64\[ns\]$",
    ):
        DataFrame[_schema(AwareDatetime)](_frame("datetime64[ns]", NAIVE))


def test_optional_aware_datetime_accepts_an_untyped_all_null_column():
    assert len(DataFrame[_schema(AwareDatetime | None)](pd.DataFrame({"a": [None]}))) == 1


class IntIndex(Protocol):
    __index__: Int32
    a: int


class NamedIntIndex(Protocol):
    __index__: Annotated[Int32, "id"]
    a: int


def test_index_width_is_checked():
    df = pd.DataFrame({"a": [1, 2]}, index=pd.Index([1, 2], dtype="int32"))
    assert len(DataFrame[IntIndex](df)) == 2

    with pytest.raises(ValidationError, match=r"^Index: expected int \(Bits\(32\)\), got int64$"):
        DataFrame[IntIndex](pd.DataFrame({"a": [1, 2]}, index=pd.Index([1, 2], dtype="int64")))


def test_index_name_follows_a_marker():
    df = pd.DataFrame({"a": [1, 2]}, index=pd.Index([1, 2], dtype="int32", name="id"))

    assert len(DataFrame[NamedIntIndex](df)) == 2


class OptionalMarkedIndex(Protocol):
    __index__: Annotated[int | None, "id", Bits(32)]
    a: int


def test_index_marker_outside_optional_applies_to_its_type():
    df = pd.DataFrame({"a": [1, 2]}, index=pd.Index([1, None], dtype="Int32", name="id"))
    assert len(DataFrame[OptionalMarkedIndex](df)) == 2

    with pytest.raises(ValidationError, match=r"^Index: expected int \(Bits\(32\)\), got Int64$"):
        DataFrame[OptionalMarkedIndex](df.set_axis(df.index.astype("Int64")))
    assert DataFrame[OptionalMarkedIndex].make_empty().index.dtype == "int32"


class MultiIndexSchema(Protocol):
    __index__: Annotated[tuple[Int32, NaiveDatetime], ("id", "at")]
    a: int


def test_multiindex_levels_check_their_markers():
    index = pd.MultiIndex.from_arrays(
        [pd.Index([1, 2], dtype="int32"), pd.DatetimeIndex(NAIVE)], names=["id", "at"]
    )
    assert len(DataFrame[MultiIndexSchema](pd.DataFrame({"a": [1, 2]}, index=index))) == 2

    index = pd.MultiIndex.from_arrays(
        [pd.Index([1, 2], dtype="int64"), pd.DatetimeIndex(NAIVE)], names=["id", "at"]
    )
    with pytest.raises(
        ValidationError, match=r"^Index level 0 \('id'\): expected int \(Bits\(32\)\), got int64$"
    ):
        DataFrame[MultiIndexSchema](pd.DataFrame({"a": [1, 2]}, index=index))


@pytest.mark.parametrize("dtype", ["int64", "int8", "Int64", "float64", "object"])
def test_coerce_converts_integers_to_the_width(dtype: str):
    coerced = DataFrame[_schema(Int32)].coerce(_frame(dtype, [1, 2]))

    pd.testing.assert_frame_equal(coerced, _frame("int32", [1, 2]))


def test_coerce_converts_an_optional_width_to_its_masked_dtype():
    coerced = DataFrame[_schema(Int32 | None)].coerce(_frame("float64", [1.0, None]))

    pd.testing.assert_frame_equal(coerced, _frame("Int32", [1, None]))


def test_coerce_leaves_a_column_of_the_width():
    df = _frame("Int32", [1, 2])

    assert DataFrame[_schema(Int32)].coerce(df)["a"].dtype == "Int32"


def test_coerce_reports_integers_beyond_the_width():
    with pytest.raises(
        ValidationError,
        match=r"^Column 'a': cannot coerce int64 to int \(Bits\(8\)\) without losing values",
    ) as e:
        DataFrame[_schema(Int8)].coerce(_frame("int64", [1, 300]))

    assert e.value.check == "coerce"


@pytest.mark.parametrize("dtype", ["float64", "object"])
def test_coerce_rebuilds_an_all_null_column_in_the_width(dtype: str):
    df = pd.DataFrame({"a": pd.Series([None, None], dtype=dtype)})

    assert DataFrame[_schema(Int16 | None)].coerce(df)["a"].dtype == "Int16"


def test_coerce_does_not_add_or_drop_a_time_zone():
    aware = pd.DataFrame({"a": pd.Series(NAIVE).dt.tz_localize("UTC")})
    naive = _frame("datetime64[ns]", NAIVE)

    with pytest.raises(ValidationError, match=r"expected datetime \(Naive\(\)\)"):
        DataFrame[_schema(NaiveDatetime)].coerce(aware)
    with pytest.raises(ValidationError, match=r"expected datetime \(Aware\(\)\)"):
        DataFrame[_schema(AwareDatetime)].coerce(naive)


def test_coerce_rebuilds_an_all_null_column_in_a_time_zone():
    df = pd.DataFrame({"a": [None, None]})

    coerced = DataFrame[_schema(AwareDatetime | None)].coerce(df)

    assert coerced["a"].dtype == pd.DatetimeTZDtype("ns", "UTC")


class Marked(Protocol):
    __index__: Annotated[Int16, "id"]
    a: Int32
    b: Int8 | None
    c: NaiveDatetime
    d: AwareDatetime


def test_make_empty_builds_the_dtypes_of_the_markers():
    df = DataFrame[Marked].make_empty()

    assert df.dtypes.to_dict() == {
        "a": "int32",
        "b": "int8",
        "c": "datetime64[ns]",
        "d": pd.DatetimeTZDtype("ns", "UTC"),
    }
    assert df.index.dtype == "int16"
    assert df.index.name == "id"
    assert len(DataFrame[Marked](df)) == 0


def test_make_empty_builds_the_levels_of_a_multiindex():
    df = DataFrame[MultiIndexSchema].make_empty()

    assert isinstance(df.index, pd.MultiIndex)
    assert [str(level.dtype) for level in df.index.levels] == ["int32", "datetime64[ns]"]
    assert len(DataFrame[MultiIndexSchema](df)) == 0


class MisplacedIndexMarker(Protocol):
    __index__: Annotated[str, Bits(32)]
    a: int


def test_misplaced_index_marker_names_the_index():
    with pytest.raises(
        ValidationError, match=r"^Index: Bits\(32\) can only be used on int, not str"
    ):
        DataFrame[MisplacedIndexMarker](pd.DataFrame({"a": [1]}, index=["x"]))
