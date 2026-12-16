"""Tests for DataFrame[Schema].coerce, which converts columns to the schema's types losslessly."""

from datetime import datetime, timedelta
from typing import Annotated, Literal, Optional, Protocol

import pandas as pd
import pandas.testing as pdt
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame
from pavise.validators import Range


class Ints(Protocol):
    a: int


def test_coerce_converts_integral_floats_to_int() -> None:
    coerced = DataFrame[Ints].coerce(pd.DataFrame({"a": [1.0, 2.0]}))

    assert type(coerced) is DataFrame[Ints]
    pdt.assert_frame_equal(pd.DataFrame(coerced), pd.DataFrame({"a": [1, 2]}))


def test_coerce_rejects_floats_with_a_fraction_with_the_rows() -> None:
    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Ints].coerce(pd.DataFrame({"a": [1.0, 1.5, 2.0, 2.25]}))

    assert str(exc_info.value) == (
        "Column 'a': cannot coerce float64 to int without losing values\n\n"
        "Sample invalid values (showing first 2 of 2):\n"
        "  Row 1: 1.5\n"
        "  Row 3: 2.25"
    )


class OptionalInts(Protocol):
    a: int | None


class Floats(Protocol):
    a: float


class Bools(Protocol):
    a: bool


class OptionalBools(Protocol):
    a: bool | None


class Strs(Protocol):
    a: str


class Datetimes(Protocol):
    a: datetime


class Timedeltas(Protocol):
    a: timedelta


def test_coerce_keeps_nulls_of_an_optional_int_as_int64() -> None:
    coerced = DataFrame[OptionalInts].coerce(pd.DataFrame({"a": [1.0, None]}))

    pdt.assert_frame_equal(
        pd.DataFrame(coerced), pd.DataFrame({"a": pd.array([1, None], dtype="Int64")})
    )


def test_coerce_converts_an_optional_int_without_nulls_to_int64() -> None:
    coerced = DataFrame[OptionalInts].coerce(pd.DataFrame({"a": [1.0, 2.0]}))

    pdt.assert_frame_equal(
        pd.DataFrame(coerced), pd.DataFrame({"a": pd.array([1, 2], dtype="Int64")})
    )


def test_coerce_gives_an_all_null_optional_column_the_nullable_dtype() -> None:
    coerced = DataFrame[OptionalInts].coerce(pd.DataFrame({"a": [None, None]}, dtype=object))

    pdt.assert_frame_equal(
        pd.DataFrame(coerced), pd.DataFrame({"a": pd.array([None, None], dtype="Int64")})
    )


@pytest.mark.parametrize(
    ("schema", "dtype"),
    [(Ints, "int64"), (OptionalInts, "Int64"), (Bools, "bool"), (Datetimes, "datetime64[ns]")],
)
def test_coerce_gives_an_empty_object_column_the_dtype_of_the_type(
    schema: type, dtype: str
) -> None:
    # pandas gives a column without values object, as there is nothing to infer from
    coerced = DataFrame[schema].coerce(pd.DataFrame({"a": pd.Series([], dtype=object)}))

    pdt.assert_frame_equal(
        pd.DataFrame(coerced),
        pd.DataFrame({"a": pd.Series([], dtype=dtype)}),
        check_index_type=False,
    )


def test_coerce_keeps_pandas_na_of_an_optional_int_object_column() -> None:
    # Int64 columns turned into object hold pd.NA rather than None
    coerced = DataFrame[OptionalInts].coerce(
        pd.DataFrame({"a": pd.Series([1, pd.NA], dtype=object)})
    )

    pdt.assert_frame_equal(
        pd.DataFrame(coerced), pd.DataFrame({"a": pd.array([1, None], dtype="Int64")})
    )


def test_coerce_leaves_nulls_of_a_non_optional_column_to_validation() -> None:
    with pytest.raises(ValidationError, match="is non-optional but contains null values"):
        DataFrame[Ints].coerce(pd.DataFrame({"a": [1.0, None]}))


def test_coerce_converts_ints_to_float() -> None:
    coerced = DataFrame[Floats].coerce(pd.DataFrame({"a": [1, 2]}))

    pdt.assert_frame_equal(pd.DataFrame(coerced), pd.DataFrame({"a": [1.0, 2.0]}))


def test_coerce_rejects_ints_that_float_cannot_hold_exactly() -> None:
    with pytest.raises(ValidationError, match="cannot coerce int64 to float without losing"):
        DataFrame[Floats].coerce(pd.DataFrame({"a": [2**53 + 1]}))


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(pd.Series([2**53 + 1, None, 1], dtype=object), id="object"),
        pytest.param(pd.Series([2**53 + 1, pd.NA, 1], dtype=object), id="object-na"),
        pytest.param(
            pd.Series(pd.Categorical([2**53 + 1, None, 1], categories=[2**53 + 1, 1])),
            id="category",
        ),
    ],
)
def test_coerce_keeps_ints_with_nulls_that_float_would_round(values: pd.Series) -> None:
    """Int64 holds them, so they are not read through float64"""
    coerced = DataFrame[OptionalInts].coerce(pd.DataFrame({"a": values}))

    pdt.assert_frame_equal(
        pd.DataFrame(coerced),
        pd.DataFrame({"a": pd.array([2**53 + 1, None, 1], dtype="Int64")}),
    )


def test_coerce_keeps_int_objects_that_float_would_round_for_an_annotated_dtype() -> None:
    class MaskedInts(Protocol):
        a: Optional[pd.Int64Dtype()]  # type: ignore[valid-type]  # noqa: UP045

    values = pd.Series([2**53 + 1, None], dtype=object)

    coerced = DataFrame[MaskedInts].coerce(pd.DataFrame({"a": values}))

    pdt.assert_frame_equal(
        pd.DataFrame(coerced), pd.DataFrame({"a": pd.array([2**53 + 1, None], dtype="Int64")})
    )


def test_coerce_keeps_int_objects_with_nulls_beyond_int64_for_an_unsigned_dtype() -> None:
    class MaskedUInts(Protocol):
        a: Optional[pd.UInt64Dtype()]  # type: ignore[valid-type]  # noqa: UP045

    values = pd.Series([2**64 - 1, None], dtype=object)

    coerced = DataFrame[MaskedUInts].coerce(pd.DataFrame({"a": values}))

    pdt.assert_frame_equal(
        pd.DataFrame(coerced), pd.DataFrame({"a": pd.array([2**64 - 1, None], dtype="UInt64")})
    )


def test_coerce_rejects_int_objects_with_nulls_that_float_cannot_hold() -> None:
    class OptionalFloats(Protocol):
        a: float | None

    values = pd.Series([2**53 + 1, None], dtype=object)

    with pytest.raises(ValidationError, match="cannot coerce object to float without losing"):
        DataFrame[OptionalFloats].coerce(pd.DataFrame({"a": values}))


def test_coerce_rejects_int_objects_with_nulls_beyond_int64() -> None:
    values = pd.Series([2**63, None], dtype=object)

    with pytest.raises(ValidationError, match="cannot coerce object to int without losing"):
        DataFrame[OptionalInts].coerce(pd.DataFrame({"a": values}))


def test_coerce_rejects_negative_values_for_an_unsigned_dtype() -> None:
    class Unsigned(Protocol):
        a: pd.UInt64Dtype()  # type: ignore[valid-type]

    with pytest.raises(ValidationError, match="Row 0: -1"):
        DataFrame[Unsigned].coerce(pd.DataFrame({"a": [-1]}))


def test_coerce_converts_zeros_and_ones_to_bool() -> None:
    coerced = DataFrame[Bools].coerce(pd.DataFrame({"a": [0, 1]}))

    pdt.assert_frame_equal(pd.DataFrame(coerced), pd.DataFrame({"a": [False, True]}))


def test_coerce_rejects_numbers_other_than_zero_and_one_for_bool() -> None:
    with pytest.raises(ValidationError, match="cannot coerce int64 to bool without losing"):
        DataFrame[Bools].coerce(pd.DataFrame({"a": [0, 2]}))


def test_coerce_converts_bools_to_int() -> None:
    coerced = DataFrame[Ints].coerce(pd.DataFrame({"a": [False, True]}))

    pdt.assert_frame_equal(pd.DataFrame(coerced), pd.DataFrame({"a": [0, 1]}))


def test_coerce_keeps_nulls_of_optional_bool_objects_as_boolean() -> None:
    coerced = DataFrame[OptionalBools].coerce(pd.DataFrame({"a": [True, None]}, dtype=object))

    pdt.assert_frame_equal(
        pd.DataFrame(coerced), pd.DataFrame({"a": pd.array([True, None], dtype="boolean")})
    )


@pytest.mark.parametrize(
    ("schema", "values", "expected"),
    [
        pytest.param(Ints, [1, 2], pd.Series([1, 2]), id="int"),
        pytest.param(Floats, [1.5, 2], pd.Series([1.5, 2.0]), id="float"),
        pytest.param(
            Datetimes,
            [datetime(2024, 1, 1), datetime(2024, 1, 2)],
            pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"])),
            id="datetime",
        ),
        pytest.param(
            Timedeltas,
            [timedelta(days=1)],
            pd.Series(pd.to_timedelta(["1 day"])),
            id="timedelta",
        ),
    ],
)
def test_coerce_converts_python_objects_to_the_dtype_of_the_type(
    schema: type, values: list[object], expected: pd.Series
) -> None:
    coerced = DataFrame[schema].coerce(pd.DataFrame({"a": pd.Series(values, dtype=object)}))

    pdt.assert_frame_equal(pd.DataFrame(coerced), pd.DataFrame({"a": expected}))


@pytest.mark.parametrize(
    ("schema", "values"),
    [
        pytest.param(Ints, ["1"], id="str to int"),
        pytest.param(Floats, ["1.5"], id="str to float"),
        pytest.param(Datetimes, ["2024-01-01"], id="str to datetime"),
    ],
)
def test_coerce_does_not_parse_strings(schema: type, values: list[str]) -> None:
    with pytest.raises(ValidationError, match="expected"):
        DataFrame[schema].coerce(pd.DataFrame({"a": pd.Series(values, dtype=object)}))


def test_coerce_converts_the_values_of_a_literal() -> None:
    class Levels(Protocol):
        a: Literal[1, 2]

    coerced = DataFrame[Levels].coerce(pd.DataFrame({"a": [1.0, 2.0]}))

    pdt.assert_frame_equal(pd.DataFrame(coerced), pd.DataFrame({"a": [1, 2]}))


def test_coerce_converts_to_an_annotated_masked_dtype() -> None:
    class NullableInts(Protocol):
        a: Optional[pd.Int64Dtype()]  # type: ignore[valid-type]  # noqa: UP045

    coerced = DataFrame[NullableInts].coerce(pd.DataFrame({"a": [1.0, None]}))

    pdt.assert_frame_equal(
        pd.DataFrame(coerced), pd.DataFrame({"a": pd.array([1, None], dtype="Int64")})
    )


def test_coerce_converts_a_time_zone_to_the_annotated_one() -> None:
    class Utc(Protocol):
        a: pd.DatetimeTZDtype("ns", "UTC")  # type: ignore[valid-type]

    tokyo = pd.Series(pd.to_datetime(["2024-01-01 09:00"]).tz_localize("Asia/Tokyo"))

    coerced = DataFrame[Utc].coerce(pd.DataFrame({"a": tokyo}))

    expected = pd.Series(
        pd.to_datetime(["2024-01-01 00:00"]).tz_localize("UTC"), dtype="datetime64[ns, UTC]"
    )
    pdt.assert_frame_equal(pd.DataFrame(coerced), pd.DataFrame({"a": expected}))


def test_coerce_does_not_assume_a_time_zone_for_naive_datetimes() -> None:
    class Utc(Protocol):
        a: pd.DatetimeTZDtype("ns", "UTC")  # type: ignore[valid-type]

    with pytest.raises(ValidationError, match="expected datetime64\\[ns, UTC\\], got datetime64"):
        DataFrame[Utc].coerce(pd.DataFrame({"a": pd.to_datetime(["2024-01-01"])}))


def test_coerce_leaves_columns_of_the_declared_type_as_they_are() -> None:
    coerced = DataFrame[Ints].coerce(pd.DataFrame({"a": pd.Series([1], dtype="int32")}))

    assert coerced["a"].dtype == "int32"


def test_coerce_does_not_modify_the_given_dataframe() -> None:
    given = pd.DataFrame({"a": [1.0]})

    DataFrame[Ints].coerce(given)

    pdt.assert_frame_equal(given, pd.DataFrame({"a": [1.0]}))


def test_coerce_leaves_union_columns_to_validation() -> None:
    class IntOrStr(Protocol):
        a: int | str

    with pytest.raises(ValidationError, match="expected int \\| str"):
        DataFrame[IntOrStr].coerce(pd.DataFrame({"a": [1.5]}))


def test_coerce_validates_the_converted_values() -> None:
    class Small(Protocol):
        a: Annotated[int, Range(0, 1)]

    with pytest.raises(ValidationError, match="Row 0: 5"):
        DataFrame[Small].coerce(pd.DataFrame({"a": [5.0]}))


def test_coerce_rejects_extra_columns_in_strict_mode() -> None:
    with pytest.raises(ValidationError, match="Strict mode: unexpected columns \\['b'\\]"):
        DataFrame[Ints].coerce(pd.DataFrame({"a": [1.0], "b": [1]}), strict=True)


def test_coerce_converts_a_column_named_self() -> None:
    class SelfColumn(Protocol):
        self: int

    coerced = DataFrame[SelfColumn].coerce(pd.DataFrame({"self": [1.0]}))

    pdt.assert_frame_equal(pd.DataFrame(coerced), pd.DataFrame({"self": [1]}))


class Int64Class(Protocol):
    a: pd.Int64Dtype


class Float64Class(Protocol):
    a: pd.Float64Dtype


class BooleanClass(Protocol):
    a: pd.BooleanDtype


@pytest.mark.parametrize(
    ("schema", "values", "expected"),
    [
        pytest.param(Int64Class, pd.Series([1, 2]), pd.array([1, 2], dtype="Int64"), id="int"),
        pytest.param(
            Int64Class, pd.Series([1.0, 2.0]), pd.array([1, 2], dtype="Int64"), id="float"
        ),
        pytest.param(
            Float64Class, pd.Series([1, 2]), pd.array([1.0, 2.0], dtype="Float64"), id="to-float"
        ),
        pytest.param(
            BooleanClass,
            pd.Series([True, False]),
            pd.array([True, False], dtype="boolean"),
            id="bool",
        ),
    ],
)
def test_coerce_converts_to_a_dtype_written_as_a_class(
    schema: type, values: pd.Series, expected: pd.api.extensions.ExtensionArray
) -> None:
    """A dtype class reads as its default instance, as in validation and make_empty()"""
    coerced = DataFrame[schema].coerce(pd.DataFrame({"a": values}))

    pdt.assert_frame_equal(pd.DataFrame(coerced), pd.DataFrame({"a": expected}))


def test_coerce_rejects_values_a_dtype_class_cannot_hold() -> None:
    with pytest.raises(ValidationError, match="cannot coerce float64 to Int64 without losing"):
        DataFrame[Int64Class].coerce(pd.DataFrame({"a": [1.5]}))


def test_coerce_leaves_a_column_of_another_instance_of_a_dtype_class() -> None:
    """Validation accepts any instance of a dtype class, such as pyarrow strings"""
    pytest.importorskip("pyarrow")

    class Strings(Protocol):
        a: pd.StringDtype

    # The storage the default instance does not have, which depends on the pandas version
    other = "python" if pd.StringDtype().storage == "pyarrow" else "pyarrow"
    df = pd.DataFrame({"a": pd.array(["x"], dtype=pd.StringDtype(other))})

    assert df["a"].dtype != pd.StringDtype()
    pdt.assert_frame_equal(pd.DataFrame(DataFrame[Strings].coerce(df)), df)


class StringClass(Protocol):
    a: Optional[pd.StringDtype]  # noqa: UP045


class StringInstance(Protocol):
    a: Optional[pd.StringDtype()]  # type: ignore[valid-type]  # noqa: UP045


@pytest.mark.parametrize("schema", [StringClass, StringInstance])
def test_coerce_converts_python_strings_to_a_string_dtype(schema: type) -> None:
    coerced = DataFrame[schema].coerce(pd.DataFrame({"a": ["x", None]}, dtype=object))

    pdt.assert_frame_equal(
        pd.DataFrame(coerced), pd.DataFrame({"a": pd.array(["x", None], dtype=pd.StringDtype())})
    )


@pytest.mark.parametrize("kind", ["arrow", "category"])
def test_coerce_converts_other_string_columns_to_a_string_dtype(kind: str) -> None:
    if kind == "arrow":
        pa = pytest.importorskip("pyarrow")
        values = pd.array(["x", None], dtype=pd.ArrowDtype(pa.large_string()))
    else:
        values = pd.Categorical(["x", None])

    coerced = DataFrame[StringClass].coerce(pd.DataFrame({"a": values}))

    pdt.assert_frame_equal(
        pd.DataFrame(coerced), pd.DataFrame({"a": pd.array(["x", None], dtype=pd.StringDtype())})
    )


def test_coerce_does_not_turn_other_objects_into_strings() -> None:
    class Strings(Protocol):
        a: pd.StringDtype

    with pytest.raises(ValidationError, match="expected StringDtype"):
        DataFrame[Strings].coerce(pd.DataFrame({"a": [1, "x"]}, dtype=object))


def test_coerce_leaves_a_dtype_class_that_needs_arguments_to_validation() -> None:
    """DatetimeTZDtype has no default instance: the time zone is not known"""

    class Aware(Protocol):
        a: pd.DatetimeTZDtype

    with pytest.raises(ValidationError, match="expected DatetimeTZDtype"):
        DataFrame[Aware].coerce(pd.DataFrame({"a": pd.to_datetime(["2024-01-01"])}))
