"""Tests for optional columns that hold only nulls (polars)."""

from datetime import date, datetime
from enum import Enum
from typing import Annotated, Any, Literal, Optional, Protocol

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pavise.checks import Check, Checked
from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, LazyFrame
from pavise.validators import Ge, MaxLen


class Optionals(Protocol):
    s: Annotated[str, MaxLen(3)] | None
    i: Annotated[int, Ge(0)] | None
    d: datetime | None
    lit: Literal["a", "b"] | None


DTYPES = [pl.Float64, pl.Int64, pl.Boolean, pl.String, pl.Datetime, pl.Duration, pl.Null]


def _all_null(dtype: type[pl.DataType], rows: int = 2) -> pl.DataFrame:
    return pl.DataFrame({c: pl.Series([None] * rows, dtype=dtype) for c in ("s", "i", "d", "lit")})


@pytest.mark.parametrize("rows", [2, 0])
def test_all_null_column_of_null_dtype_passes_an_optional_column(rows: int):
    """pl.Null is the dtype polars gives a column without values"""
    df = _all_null(pl.Null, rows)

    assert_frame_equal(DataFrame[Optionals](df), df)


@pytest.mark.parametrize("rows", [2, 0])
def test_lazyframe_accepts_a_null_dtype_for_an_optional_column_as_dataframe_does(rows: int):
    """The schema alone tells that a pl.Null column holds only nulls"""
    df = _all_null(pl.Null, rows)

    assert_frame_equal(LazyFrame[Optionals](df.lazy()).collect(), DataFrame[Optionals](df))


# typing caches Literals that differ only in order as one, so one written in another test
# could come back with its values in the order written here
@pytest.mark.parametrize("annotation", [float, bool, date, Literal["only-null", 7]])
def test_lazyframe_accepts_a_null_dtype_for_other_optional_types(annotation: Any):
    class Schema(Protocol):
        a: annotation | None  # pyright: ignore[reportInvalidTypeForm]

    lf = pl.LazyFrame({"a": pl.Series([None], dtype=pl.Null)})

    assert_frame_equal(LazyFrame[Schema](lf).collect(), lf.collect())


def test_lazyframe_accepts_a_null_dtype_for_a_literal_that_allows_none():
    class Schema(Protocol):
        a: Literal["a", None]

    lf = pl.LazyFrame({"a": pl.Series([None], dtype=pl.Null)})

    assert_frame_equal(LazyFrame[Schema](lf).collect(), lf.collect())


@pytest.mark.parametrize(
    ("annotation", "message"),
    [
        # As DataFrame does: the validators see the declared dtype, or pl.Null for a Literal
        # or union, which it does not rebuild
        (Annotated[str | None, Ge(1)], "Ge requires a numeric or temporal column, got String"),
        (Annotated[Literal[1, 2] | None, Ge(1)], "Ge requires a numeric .* got Null"),
        (Annotated[int | str | None, Ge(1)], "Ge requires a numeric .* got Null"),
        (complex | None, "unsupported type"),
    ],
)
def test_lazyframe_rejects_a_null_dtype_for_an_optional_column_dataframe_rejects(
    annotation: Any, message: str
):
    class Schema(Protocol):
        a: annotation  # pyright: ignore[reportInvalidTypeForm]

    lf = pl.LazyFrame({"a": pl.Series([None], dtype=pl.Null)})

    with pytest.raises(ValidationError, match=message):
        DataFrame[Schema](lf.collect())
    with pytest.raises(ValidationError, match=message):
        LazyFrame[Schema](lf)


def test_lazyframe_rejects_a_null_dtype_for_an_optional_column_declared_with_a_dtype():
    """As DataFrame does: the column must have the declared dtype"""

    class Schema(Protocol):
        a: pl.Date | None

    with pytest.raises(ValidationError, match="expected Date, got Null"):
        LazyFrame[Schema](pl.LazyFrame({"a": pl.Series([None], dtype=pl.Null)}))


@pytest.mark.parametrize("annotation", [int, float, str, bool, date, datetime])
def test_lazyframe_rejects_a_null_dtype_for_a_non_optional_column(annotation: type):
    class Schema(Protocol):
        a: annotation  # pyright: ignore[reportInvalidTypeForm]

    with pytest.raises(ValidationError, match=f"expected {annotation.__name__}, got Null"):
        LazyFrame[Schema](pl.LazyFrame({"a": pl.Series([], dtype=pl.Null)}))


@pytest.mark.parametrize(
    ("column", "dtype", "message"),
    [
        ("s", pl.Float64, "expected str, got Float64"),
        ("s", pl.Int64, "expected str, got Int64"),
        ("i", pl.String, "expected int, got String"),
        ("d", pl.Float64, "expected datetime, got Float64"),
    ],
)
def test_all_null_column_of_another_type_fails(column: str, dtype: type[pl.DataType], message: str):
    """DataFrame[S] promises the columns' types, which such a column would not keep"""
    df = _all_null(pl.Null).with_columns(pl.Series(column, [None, None], dtype=dtype))

    with pytest.raises(ValidationError, match=f"^Column '{column}': {message}"):
        DataFrame[Optionals](df)


@pytest.mark.parametrize("dtype", DTYPES)
def test_coerce_gives_an_all_null_column_the_declared_dtype(dtype: type[pl.DataType]):
    coerced = DataFrame[Optionals].coerce(_all_null(dtype))

    assert coerced.schema["s"] == pl.String
    assert coerced.schema["i"] == pl.Int64
    assert coerced.schema["d"] == pl.Datetime
    assert coerced.null_count().row(0) == (2, 2, 2, 2)


class OptionalList(Protocol):
    tags: list[str] | None


def test_all_null_column_of_null_dtype_passes_an_optional_list_column():
    df = pl.DataFrame({"tags": pl.Series([None], dtype=pl.Null)})

    assert DataFrame[OptionalList](df).height == 1


def test_all_null_column_of_another_type_fails_an_optional_list_column():
    df = pl.DataFrame({"tags": pl.Series([None], dtype=pl.Float64)})

    with pytest.raises(ValidationError, match="^Column 'tags': expected list"):
        DataFrame[OptionalList](df)


class Address(Protocol):
    city: str


class RequiredNested(Protocol):
    tags: list[str]
    address: Address


@pytest.mark.parametrize("rows", [0, 2])
@pytest.mark.parametrize("column, expected", [("tags", r"list\[str\]"), ("address", "Address")])
def test_null_dtype_fails_a_required_list_or_struct_column(rows: int, column: str, expected: str):
    """As for a scalar column: pl.Null passes only an optional column, even without rows"""
    df = pl.DataFrame(
        {
            "tags": pl.Series([[]] * rows, dtype=pl.List(pl.String)),
            "address": pl.Series([{"city": "Tokyo"}] * rows, dtype=pl.Struct({"city": pl.String})),
        }
    ).with_columns(pl.Series(column, [None] * rows, dtype=pl.Null))
    message = f"^Column '{column}': expected {expected}, got Null"

    with pytest.raises(ValidationError, match=message):
        DataFrame[RequiredNested](df)
    with pytest.raises(ValidationError, match=message):
        LazyFrame[RequiredNested](df.lazy())


def test_coerce_rebuilds_an_empty_null_column_of_a_required_list_or_struct_column():
    df = pl.DataFrame(
        {"tags": pl.Series([], dtype=pl.Null), "address": pl.Series([], dtype=pl.Null)}
    )

    coerced = DataFrame[RequiredNested].coerce(df)

    assert coerced.schema == pl.Schema(
        {"tags": pl.List(pl.String), "address": pl.Struct({"city": pl.String})}
    )


class Required(Protocol):
    s: str


@pytest.mark.parametrize("dtype", DTYPES)
def test_coerce_reports_the_nulls_of_an_all_null_required_column(dtype: type[pl.DataType]):
    """As for a column of pl.Null, whatever dtype the nulls were given"""
    df = pl.DataFrame({"s": pl.Series([None], dtype=dtype)})

    with pytest.raises(ValidationError, match="^Column 's': is non-optional but contains null"):
        DataFrame[Required].coerce(df)


def test_coerce_rebuilds_an_all_null_optional_list_column():
    df = pl.DataFrame({"tags": pl.Series([None, None], dtype=pl.Float64)})

    coerced = DataFrame[OptionalList].coerce(df)

    assert coerced.schema["tags"] == pl.List(pl.String)
    assert coerced["tags"].null_count() == 2


class LiteralsAndUnions(Protocol):
    word: Literal["x", "y"] | None
    number: Literal[1, 2] | None
    either: int | str | None


LITERAL_UNION_COLUMNS = ("word", "number", "either")


def _null_columns() -> pl.DataFrame:
    return pl.DataFrame({c: pl.Series([None, None], dtype=pl.Null) for c in LITERAL_UNION_COLUMNS})


@pytest.mark.parametrize(
    ("column", "dtype"),
    [
        ("word", pl.String),
        ("number", pl.Int64),
        ("either", pl.Int64),
        ("either", pl.String),
        ("either", pl.Object),
    ],
)
def test_all_null_column_in_a_dtype_of_a_literal_or_union_type_passes(
    column: str, dtype: type[pl.DataType]
):
    df = _null_columns().with_columns(pl.Series(column, [None, None], dtype=dtype))

    assert DataFrame[LiteralsAndUnions](df).height == 2


@pytest.mark.parametrize(
    ("column", "dtype", "message"),
    [
        ("word", pl.Float64, "expected str, got Float64"),
        ("number", pl.String, "expected int, got String"),
        ("either", pl.Float64, "expected int | str, got Float64"),
        ("either", pl.Datetime, "expected int | str, got Datetime"),
    ],
)
def test_all_null_column_of_another_type_fails_a_literal_or_union(
    column: str, dtype: type[pl.DataType], message: str
):
    df = _null_columns().with_columns(pl.Series(column, [None, None], dtype=dtype))

    with pytest.raises(ValidationError, match=f"^Column '{column}': {message}"):
        DataFrame[LiteralsAndUnions](df)


def test_coerce_rebuilds_all_null_literal_and_union_columns():
    df = pl.DataFrame(
        {
            "word": pl.Series([None, None], dtype=pl.Float64),
            "number": pl.Series([None, None], dtype=pl.String),
            "either": pl.Series([None, None], dtype=pl.Datetime),
        }
    )

    coerced = DataFrame[LiteralsAndUnions].coerce(df)

    assert coerced.schema == pl.Schema({"word": pl.String, "number": pl.Int64, "either": pl.Null})


class Flag(Enum):
    ON = "on"


class OtherLiterals(Protocol):
    word: Literal["x", "y"] | None
    raw: Literal[b"x"] | None
    flag: Literal[Flag.ON] | None


@pytest.mark.parametrize("rows", [2, 0])
@pytest.mark.parametrize(
    ("column", "dtype"),
    [
        ("word", pl.Categorical()),
        ("word", pl.Enum(["x", "y"])),
        ("raw", pl.Binary()),
        ("flag", pl.Object()),
    ],
)
def test_all_null_column_in_a_dtype_a_literal_holds_its_values_in_passes(
    column: str, dtype: pl.DataType, rows: int
):
    """Categorical and Enum hold strings, and pavise has no dtype check for bytes or Enum
    members, whose values the Literal check accepts in these dtypes"""
    df = pl.DataFrame({c: pl.Series([None] * rows, dtype=pl.Null) for c in ("word", "raw", "flag")})
    df = df.with_columns(pl.Series(column, [None] * rows, dtype=dtype))

    assert DataFrame[OtherLiterals](df).height == rows


def test_make_empty_of_a_literal_of_other_types_passes():
    DataFrame[OtherLiterals](DataFrame[OtherLiterals].make_empty())


class MixedLiteral(Protocol):
    a: Literal["x", 1] | None


def test_coerce_leaves_an_all_null_literal_column_that_validation_accepts():
    df = pl.DataFrame({"a": pl.Series([None], dtype=pl.Int64)})

    coerced = DataFrame[MixedLiteral].coerce(df)

    assert coerced.schema == df.schema


class DtypeAnnotated(Protocol):
    day: pl.Date | None
    # Optional[...], since an instance has no | operator
    at: Optional[pl.Datetime("us", "UTC")]  # type: ignore[valid-type]  # noqa: UP045
    span: pl.Duration | None
    tag: pl.Categorical | None
    small: pl.Int8 | None


@pytest.mark.parametrize("dtype", [pl.String, pl.Float64, pl.Null])
def test_coerce_rebuilds_an_all_null_column_declared_with_a_dtype(dtype: type[pl.DataType]):
    df = pl.DataFrame(
        {c: pl.Series([None, None], dtype=dtype) for c in ("day", "at", "span", "tag", "small")}
    )

    coerced = DataFrame[DtypeAnnotated].coerce(df)

    assert coerced.schema["day"] == pl.Date
    assert coerced.schema["at"] == pl.Datetime("us", "UTC")
    assert coerced.schema["span"] == pl.Duration
    assert coerced.schema["tag"] == pl.Categorical
    assert coerced.schema["small"] == pl.Int8


class DtypeClassNeedingArguments(Protocol):
    tag: pl.Enum | None
    items: pl.List | None


@pytest.mark.parametrize("dtype", [pl.String, pl.Null])
def test_coerce_leaves_an_all_null_column_of_a_dtype_class_it_cannot_build(
    dtype: type[pl.DataType],
):
    """pl.Enum and pl.List need arguments (categories, an inner dtype) to make a dtype"""
    df = pl.DataFrame({c: pl.Series([None, None], dtype=dtype) for c in ("tag", "items")})

    with pytest.raises(ValidationError, match="^Column 'tag': expected Enum"):
        DataFrame[DtypeClassNeedingArguments].coerce(df)


def test_coerce_passes_a_column_of_a_dtype_class_that_needs_arguments():
    df = pl.DataFrame({"tag": pl.Series(["x"], dtype=pl.Enum(["x"])), "items": [[1]]})

    coerced = DataFrame[DtypeClassNeedingArguments].coerce(df)

    assert_frame_equal(coerced, df)


class AlwaysPasses(Check):
    def __call__(self, df: pl.DataFrame) -> pl.Expr:
        return pl.lit(True)


class CheckedUnion(Checked[AlwaysPasses], Protocol):
    a: int | str | None


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Datetime])
def test_coerce_rebuilds_an_all_null_column_in_one_chunk(dtype: type[pl.DataType]):
    """polars < 1.9 leaves an all-null Null series in two chunks, over which a pl.lit in
    the returned DataFrame would be evaluated once per chunk (pavise#268)"""
    df = pl.DataFrame({"a": pl.Series([None] * 9, dtype=dtype)})

    coerced = DataFrame[CheckedUnion].coerce(df)

    assert coerced["a"].n_chunks() == 1
    assert coerced.height == 9
