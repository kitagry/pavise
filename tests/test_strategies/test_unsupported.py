"""Schemas the generator cannot satisfy are rejected when the strategy is created."""

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Annotated, Any, Literal, Protocol

import pandas as pd
import polars as pl
import pytest
from hypothesis.errors import InvalidArgument

from pavise._strategies.strategy import Backend, dataframes
from pavise.checks import Key, UniqueKeys, dataframe_check
from pavise.types import NotRequiredColumn
from pavise.validators import (
    Custom,
    Ge,
    In,
    MaxLen,
    MinLen,
    Range,
    Regex,
    Unique,
)


class RegexSchema(Protocol):
    email: Annotated[str, Regex(r"\w+@\w+")]


class CustomSchema(Protocol):
    even: Annotated[int, Custom(lambda v: v % 2 == 0, "must be even")]


class NotRequiredSchema(Protocol):
    age: NotRequiredColumn[int]


class IndexSchema(Protocol):
    __index__: int


class ListSchema(Protocol):
    tags: list[str]


@dataclass
class Point:
    x: int


class StructSchema(Protocol):
    point: Point


class UnionSchema(Protocol):
    value: int | str


class AnySchema(Protocol):
    value: Any


class PandasDtypeSchema(Protocol):
    value: pd.Int32Dtype


class PolarsDtypeSchema(Protocol):
    value: pl.Int32


class Columns(Protocol):
    a: int
    b: int


class KeyedSchema(Columns, UniqueKeys[Key[Literal["a", "b"]]], Protocol): ...


@dataframe_check(lambda df: df["a"] < df["b"], name="a_below_b")
class CheckedSchema(Protocol):
    a: int
    b: int


class EmptyRangeSchema(Protocol):
    value: Annotated[int, Range(5, 1)]


class EmptyFloatRangeSchema(Protocol):
    value: Annotated[float, Ge(2), Range(0, 1)]


class NoAllowedValueSchema(Protocol):
    value: Annotated[int, In([1, 2]), Ge(3)]


class LengthsSchema(Protocol):
    value: Annotated[str, MinLen(5), MaxLen(3)]


class LengthOnIntSchema(Protocol):
    value: Annotated[int, MinLen(1)]


class RangeOnStrSchema(Protocol):
    value: Annotated[str, Range(0, 1)]


class RangeOnBoolSchema(Protocol):
    value: Annotated[bool, Range(0, 1)]


class DateBoundOnIntSchema(Protocol):
    value: Annotated[int, Ge(date(2020, 1, 1))]


class AwareBoundSchema(Protocol):
    value: Annotated[datetime, Ge(datetime(2020, 1, 1, tzinfo=timezone.utc))]


class MixedLiteralSchema(Protocol):
    value: Literal[1, "a"]


class InfiniteIntBoundSchema(Protocol):
    value: Annotated[int, Ge(float("inf"))]


class NanBoundSchema(Protocol):
    value: Annotated[float, Ge(float("nan"))]


class NoneLiteralSchema(Protocol):
    value: Literal[None]


class DateInDatetimeSchema(Protocol):
    value: Annotated[datetime, In([date(2020, 1, 1)])]


class UniqueBoolSchema(Protocol):
    flag: Annotated[bool, Unique()]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize(
    ("schema", "message"),
    [
        (RegexSchema, r"'email'.*Regex"),
        (CustomSchema, r"'even'.*Custom"),
        (NotRequiredSchema, r"'age'.*NotRequiredColumn"),
        (IndexSchema, r"'__index__'"),
        (ListSchema, r"'tags'.*list"),
        (StructSchema, r"'point'.*Point"),
        (UnionSchema, r"'value'.*int \| str"),
        (AnySchema, r"'value'.*Any"),
        (PandasDtypeSchema, r"'value'.*Int32Dtype"),
        (PolarsDtypeSchema, r"'value'.*Int32"),
        (KeyedSchema, r"UniqueKeys"),
        (CheckedSchema, r"a_below_b"),
        (EmptyRangeSchema, r"'value'.*no value"),
        (EmptyFloatRangeSchema, r"'value'.*no value"),
        (NoAllowedValueSchema, r"'value'.*no value"),
        (LengthsSchema, r"'value'.*no value"),
        (LengthOnIntSchema, r"'value'.*MinLen"),
        (RangeOnStrSchema, r"'value'.*Range"),
        (RangeOnBoolSchema, r"'value'.*Range"),
        (DateBoundOnIntSchema, r"'value'.*Ge"),
        (AwareBoundSchema, r"'value'.*time zone"),
        (MixedLiteralSchema, r"'value'.*Literal"),
        (InfiniteIntBoundSchema, r"'value'.*no value"),
        (NanBoundSchema, r"'value'.*Ge bound nan"),
        (NoneLiteralSchema, r"'value'.*without a non-None value"),
        (DateInDatetimeSchema, r"'value'.*no value"),
    ],
)
def test_unsupported_schemas_are_rejected_on_creation(backend: Backend, schema: type, message: str):
    with pytest.raises(InvalidArgument, match=message):
        dataframes(schema, backend)


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_a_unique_column_with_two_values_holds_two_rows(backend: Backend):
    with pytest.raises(InvalidArgument, match="'flag'.*2"):
        dataframes(UniqueBoolSchema, backend, min_rows=3)
