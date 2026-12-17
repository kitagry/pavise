"""Tests for optional columns that hold only nulls (pandas)."""

import re
from datetime import datetime
from typing import Annotated, Literal, Optional, Protocol, cast

import pandas as pd
import pandas.testing as pdt
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame
from pavise.validators import Ge, MaxLen


class Optionals(Protocol):
    s: Annotated[str, MaxLen(3)] | None
    i: Annotated[int, Ge(0)] | None
    f: float | None
    d: datetime | None


COLUMNS = ("s", "i", "f", "d")
ALL_DTYPES = ["Float64", "Int64", "boolean", "string", "datetime64[ns]", "float64", "object"]


def _all_null(dtype: str, rows: int = 2, columns: tuple[str, ...] = COLUMNS) -> pd.DataFrame:
    return pd.DataFrame({c: pd.array([None] * rows, dtype=dtype) for c in columns})


@pytest.mark.parametrize("rows", [2, 0])
def test_all_null_object_column_passes_an_optional_column(rows: int):
    """object is the dtype pandas gives a column without values"""
    df = _all_null("object", rows)

    pdt.assert_frame_equal(pd.DataFrame(DataFrame[Optionals](df)), df)


@pytest.mark.parametrize("rows", [2, 0])
def test_all_null_float64_column_passes_an_optional_number_column(rows: int):
    """pandas stores integers with nulls as float64"""
    df = _all_null("float64", rows, ("i", "f"))

    class Numbers(Protocol):
        i: Annotated[int, Ge(0)] | None
        f: float | None

    pdt.assert_frame_equal(pd.DataFrame(DataFrame[Numbers](df)), df)


@pytest.mark.parametrize(
    ("column", "dtype", "message"),
    [
        ("s", "float64", "expected str, got float64"),
        ("d", "float64", "expected datetime, got float64"),
        ("s", "Float64", "expected str, got Float64"),
        ("s", "Int64", "expected str, got Int64"),
        ("s", "boolean", "expected str, got boolean"),
        ("s", "datetime64[ns]", "expected str, got datetime64[ns]"),
        ("i", "Float64", "expected int, got Float64"),
        ("i", "datetime64[ns]", "expected int, got datetime64[ns]"),
    ],
)
def test_all_null_column_of_another_type_fails(column: str, dtype: str, message: str):
    """DataFrame[S] promises the columns' types, which such a column would not keep"""
    df = _all_null("object")
    df[column] = pd.array([None, None], dtype=dtype)

    with pytest.raises(ValidationError, match="^" + re.escape(f"Column '{column}': {message}")):
        DataFrame[Optionals](df)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_coerce_gives_an_all_null_column_the_declared_dtype(dtype: str):
    coerced = DataFrame[Optionals].coerce(_all_null(dtype))

    # A string column already holds str, so it is left as it is
    s_dtype = "string" if dtype == "string" else "object"
    assert dict(coerced.dtypes.astype(str)) == {
        "s": s_dtype,
        "i": "Int64",
        # A Float64 column already holds float, so it is left as it is
        "f": "Float64" if dtype == "Float64" else "float64",
        "d": "datetime64[ns]",
    }
    assert coerced.isna().all().all()


@pytest.mark.parametrize("dtype", ["Float64", "category"])
def test_coerce_fills_an_all_null_str_column_with_none(dtype: str):
    coerced = DataFrame[Optionals].coerce(_all_null(dtype))

    assert coerced["s"].tolist() == [None, None]


class OptionalList(Protocol):
    tags: list[str] | None


def test_all_null_object_column_passes_an_optional_list_column():
    assert len(DataFrame[OptionalList](pd.DataFrame({"tags": [None]}))) == 1


def test_all_null_column_of_another_type_fails_an_optional_list_column():
    df = pd.DataFrame({"tags": pd.array([None], dtype="Float64")})

    with pytest.raises(ValidationError, match="^Column 'tags': expected list"):
        DataFrame[OptionalList](df)


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
def test_coerce_rebuilds_an_all_null_optional_list_column(dtype: str):
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({"tags": pd.array([None, None], dtype=dtype)})

    coerced = DataFrame[OptionalList].coerce(df)

    assert isinstance(coerced["tags"].dtype, pd.ArrowDtype)
    assert bool(coerced["tags"].isna().all())


class Address(Protocol):
    city: str


class RequiredNested(Protocol):
    tags: list[str]
    address: Address


@pytest.mark.parametrize("rows", [0, 2])
@pytest.mark.parametrize("column, expected", [("tags", r"list\[str\]"), ("address", "Address")])
def test_arrow_null_column_fails_a_required_list_or_struct_column(
    rows: int, column: str, expected: str
):
    """As for a scalar column: an untyped dtype passes only an optional column, even without rows"""
    pa = pytest.importorskip("pyarrow")
    df = pd.DataFrame(
        {
            "tags": pd.Series([[]] * rows, dtype=pd.ArrowDtype(pa.list_(pa.string()))),
            "address": pd.Series(
                [{"city": "Tokyo"}] * rows,
                dtype=pd.ArrowDtype(pa.struct([("city", pa.string())])),
            ),
        }
    )
    df[column] = pd.Series([None] * rows, dtype=pd.ArrowDtype(pa.null()))

    with pytest.raises(ValidationError, match=f"^Column '{column}': expected {expected}, got null"):
        DataFrame[RequiredNested](df)


@pytest.mark.parametrize("dtype", ["object", "null"])
def test_coerce_rebuilds_an_empty_untyped_required_list_or_struct_column(dtype: str):
    pa = pytest.importorskip("pyarrow")
    untyped = pd.ArrowDtype(pa.null()) if dtype == "null" else dtype
    df = pd.DataFrame(
        {"tags": pd.Series([], dtype=untyped), "address": pd.Series([], dtype=untyped)}
    )

    coerced = DataFrame[RequiredNested].coerce(df)

    assert coerced["tags"].dtype == pd.ArrowDtype(pa.list_(pa.string()))
    assert coerced["address"].dtype == pd.ArrowDtype(pa.struct([("city", pa.string())]))


@pytest.mark.parametrize("rows", [0, 2])
def test_arrow_null_column_passes_an_optional_list_column(rows: int):
    pa = pytest.importorskip("pyarrow")
    df = pd.DataFrame({"tags": pd.Series([None] * rows, dtype=pd.ArrowDtype(pa.null()))})

    assert len(DataFrame[OptionalList](df)) == rows


class LiteralsAndUnions(Protocol):
    word: Literal["x", "y"] | None
    number: Literal[1, 2] | None
    either: int | str | None
    text: str | bool | None


LITERAL_UNION_COLUMNS = ("word", "number", "either", "text")


@pytest.mark.parametrize(
    ("column", "dtype"),
    [
        ("word", "object"),
        ("word", "string"),
        ("number", "object"),
        ("number", "float64"),
        ("number", "Int64"),
        ("either", "object"),
        ("either", "float64"),
        ("either", "Int64"),
        ("either", "string"),
        ("text", "object"),
        ("text", "boolean"),
    ],
)
def test_all_null_column_in_a_dtype_of_a_literal_or_union_type_passes(column: str, dtype: str):
    """The dtype pandas gives a column without values, or one of a declared type"""
    df = _all_null("object", columns=LITERAL_UNION_COLUMNS)
    df[column] = pd.array([None, None], dtype=dtype)

    pdt.assert_frame_equal(pd.DataFrame(DataFrame[LiteralsAndUnions](df)), df)


@pytest.mark.parametrize(
    ("column", "dtype", "message"),
    [
        ("word", "float64", "expected str, got float64"),
        ("word", "Float64", "expected str, got Float64"),
        ("number", "string", "expected int, got string"),
        ("either", "datetime64[ns]", "expected int | str, got datetime64[ns]"),
        ("text", "float64", "expected str | bool, got float64"),
    ],
)
def test_all_null_column_of_another_type_fails_a_literal_or_union(
    column: str, dtype: str, message: str
):
    df = _all_null("object", columns=LITERAL_UNION_COLUMNS)
    df[column] = pd.array([None, None], dtype=dtype)

    with pytest.raises(ValidationError, match="^" + re.escape(f"Column '{column}': {message}")):
        DataFrame[LiteralsAndUnions](df)


def test_coerce_rebuilds_all_null_literal_and_union_columns():
    df = pd.DataFrame(
        {
            "word": pd.array([None, None], dtype="Float64"),
            "number": pd.array([None, None], dtype="string"),
            "either": pd.Series([None, None], dtype="datetime64[ns]"),
            "text": pd.array([None, None], dtype="float64"),
        }
    )

    coerced = DataFrame[LiteralsAndUnions].coerce(df)

    assert dict(coerced.dtypes.astype(str)) == {
        "word": "object",
        "number": "Int64",
        "either": "object",
        "text": "object",
    }
    assert coerced["either"].tolist() == [None, None]


@pytest.mark.parametrize("rows", [2, 0])
@pytest.mark.parametrize(
    ("column", "categories"),
    [("word", ["x", "y"]), ("number", [1, 2]), ("either", [1, 2]), ("either", [])],
)
def test_all_null_category_column_of_a_literal_or_union_type_passes(
    column: str, categories: list[object], rows: int
):
    """A category column holds values of the dtype of its categories"""
    df = _all_null("object", rows, columns=LITERAL_UNION_COLUMNS)
    df[column] = pd.Categorical([None] * rows, categories=categories)

    pdt.assert_frame_equal(pd.DataFrame(DataFrame[LiteralsAndUnions](df)), df)


def test_all_null_category_column_of_another_type_fails_a_literal():
    df = _all_null("object", columns=LITERAL_UNION_COLUMNS)
    df["number"] = pd.Categorical([None, None], categories=["x", "y"])

    with pytest.raises(ValidationError, match="^" + re.escape("Column 'number': expected int")):
        DataFrame[LiteralsAndUnions](df)


class MixedLiteral(Protocol):
    a: Literal["x", 1] | None


def test_coerce_leaves_an_all_null_literal_column_that_validation_accepts():
    df = pd.DataFrame({"a": pd.array([None], dtype="Int64")})

    coerced = DataFrame[MixedLiteral].coerce(df)

    assert str(coerced["a"].dtype) == "Int64"


class DtypeAnnotated(Protocol):
    count: pd.Int64Dtype | None
    # Optional[...], since an instance has no | operator
    at: Optional[pd.DatetimeTZDtype("ns", "UTC")]  # type: ignore[valid-type]  # noqa: UP045


@pytest.mark.parametrize("dtype", ["string", "float64", "object"])
def test_coerce_rebuilds_an_all_null_column_declared_with_a_dtype(dtype: str):
    df = pd.DataFrame({c: pd.array([None, None], dtype=dtype) for c in ("count", "at")})

    coerced = DataFrame[DtypeAnnotated].coerce(df)

    assert str(coerced["count"].dtype) == "Int64"
    assert str(coerced["at"].dtype) == "datetime64[ns, UTC]"


@pytest.mark.parametrize("dtype_class", [pd.DatetimeTZDtype, pd.ArrowDtype, pd.PeriodDtype])
def test_coerce_leaves_an_all_null_column_of_a_dtype_class_it_cannot_build(dtype_class: type):
    """Such a class needs arguments (a time zone, an Arrow type, a frequency) to make a dtype"""
    schema = type("Schema", (cast(type, Protocol),), {"__annotations__": {"a": dtype_class | None}})

    with pytest.raises(ValidationError, match="^Column 'a': expected"):
        DataFrame[schema].coerce(pd.DataFrame({"a": pd.array([None, None], dtype="string")}))


@pytest.mark.parametrize(
    "dtype",
    [pd.SparseDtype("bool", False), pd.SparseDtype("int64", 0), pd.IntervalDtype("int64")],
    ids=str,
)
def test_coerce_leaves_an_all_null_column_of_a_dtype_that_cannot_hold_nulls(dtype: object):
    """Rebuilding would fail, or turn the nulls into the fill value (False for Sparse[bool])"""
    annotations = {"a": Optional[dtype]}  # noqa: UP045
    schema = type("Schema", (cast(type, Protocol),), {"__annotations__": annotations})

    with pytest.raises(ValidationError, match="^Column 'a': expected"):
        DataFrame[schema].coerce(pd.DataFrame({"a": pd.array([None, None], dtype="object")}))
