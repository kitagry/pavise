"""Schemas the generator cannot satisfy are rejected when the strategy is created."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any, Literal, Protocol

import numpy as np
import pytest
from hypothesis.errors import InvalidArgument

from pavise._strategies.strategy import Backend, dataframes
from pavise.validators import (
    Ge,
    Gt,
    In,
    Le,
    Lt,
    MaxLen,
    MinLen,
    Range,
    Unique,
)


class ListSchema(Protocol):
    tags: list[str]


class SequenceSchema(Protocol):
    tags: Sequence[str]


@dataclass
class Point:
    x: int


class StructSchema(Protocol):
    point: Point


class UnionSchema(Protocol):
    value: int | str


class AnySchema(Protocol):
    value: Any


class EmptyRangeSchema(Protocol):
    value: Annotated[int, Range(5, 1)]


class EmptyFloatRangeSchema(Protocol):
    value: Annotated[float, Ge(2), Range(0, 1)]


class AboveInfinitySchema(Protocol):
    value: Annotated[float, Gt(float("inf"))]


class BelowInfinitySchema(Protocol):
    value: Annotated[float, Lt(float("-inf"))]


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
    value: Annotated[datetime, Ge(datetime(2020, 1, 1, tzinfo=UTC))]


class MixedLiteralSchema(Protocol):
    value: Literal[1, "a"]


class InfiniteIntBoundSchema(Protocol):
    value: Annotated[int, Ge(float("inf"))]


# numpy registers timedelta64 as an integer; neither it nor datetime64 bounds a number column
# (https://github.com/kitagry/pavise/issues/176); Bound does not name them
class NumpyDurationOnFloatSchema(Protocol):
    value: Annotated[float, Le(np.timedelta64(1, "s"))]  # pyright: ignore[reportArgumentType]


class NumpyInstantOnIntSchema(Protocol):
    value: Annotated[int, Ge(np.datetime64("2024-01-01"))]  # pyright: ignore[reportArgumentType]


# The validators refuse these numpy bounds: https://github.com/kitagry/pavise/issues/176
class NumpyMonthsBoundSchema(Protocol):
    value: Annotated[timedelta, Le(np.timedelta64(1, "M"))]  # pyright: ignore[reportArgumentType]


class NumpyInstantOnTimedeltaSchema(Protocol):
    value: Annotated[timedelta, Ge(np.datetime64("2024-01-01"))]  # pyright: ignore[reportArgumentType]


class NumpyDurationOnDateSchema(Protocol):
    value: Annotated[date, Le(np.timedelta64(1, "D"))]  # pyright: ignore[reportArgumentType]


class NoneLiteralSchema(Protocol):
    value: Literal[None]


class UniqueBoolSchema(Protocol):
    flag: Annotated[bool, Unique()]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize(
    ("schema", "message"),
    [
        (ListSchema, r"'tags'.*list"),
        (SequenceSchema, r"'tags'.*Sequence\[str\] columns cannot be generated"),
        (StructSchema, r"'point'.*Point"),
        (UnionSchema, r"'value'.*int \| str"),
        (AnySchema, r"'value'.*Any"),
        (EmptyRangeSchema, r"'value'.*no value"),
        (EmptyFloatRangeSchema, r"'value'.*no value"),
        (AboveInfinitySchema, r"'value'.*no value"),
        (BelowInfinitySchema, r"'value'.*no value"),
        (NoAllowedValueSchema, r"'value'.*no value"),
        (LengthsSchema, r"'value'.*no value"),
        (LengthOnIntSchema, r"'value'.*MinLen"),
        (RangeOnStrSchema, r"'value'.*Range"),
        (RangeOnBoolSchema, r"'value'.*Range"),
        (DateBoundOnIntSchema, r"'value'.*Ge"),
        (AwareBoundSchema, r"'value'.*time zone"),
        (MixedLiteralSchema, r"'value'.*Literal"),
        (InfiniteIntBoundSchema, r"'value'.*no value"),
        (NumpyDurationOnFloatSchema, r"'value'.*Le bound .*timedelta64.* cannot be compared"),
        (NumpyInstantOnIntSchema, r"'value'.*Ge bound .*datetime64.* cannot be compared"),
        (NumpyMonthsBoundSchema, r"'value'.*Le bound .*timedelta64.* cannot be compared"),
        (NumpyInstantOnTimedeltaSchema, r"'value'.*Ge bound .*datetime64.* cannot be compared"),
        (NumpyDurationOnDateSchema, r"'value'.*Le bound .*timedelta64.* cannot be compared"),
        (NoneLiteralSchema, r"'value'.*without a non-None value"),
    ],
)
def test_unsupported_schemas_are_rejected_on_creation(backend: Backend, schema: type, message: str):
    with pytest.raises(InvalidArgument, match=message):
        dataframes(schema, backend)


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_a_unique_column_with_two_values_holds_two_rows(backend: Backend):
    with pytest.raises(InvalidArgument, match="'flag'.*2"):
        dataframes(UniqueBoolSchema, backend, min_rows=3)
