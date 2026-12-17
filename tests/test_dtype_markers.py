"""Tests for the misuse of the integer width and time zone markers, on both backends."""

import re
from collections.abc import Callable
from datetime import date, datetime
from typing import Annotated, Any, Protocol

import pandas as pd
import polars as pl
import pytest

from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame as PandasDataFrame
from pavise.polars import DataFrame as PolarsDataFrame
from pavise.polars import LazyFrame
from pavise.types import Aware, Bits, Int32, Naive, NaiveDatetime

VALIDATE: dict[str, Callable[[type, dict[str, list[Any]]], object]] = {
    "pandas": lambda schema, data: PandasDataFrame[schema](pd.DataFrame(data)),
    "polars": lambda schema, data: PolarsDataFrame[schema](pl.DataFrame(data)),
    "polars lazy": lambda schema, data: LazyFrame[schema](pl.LazyFrame(data)),
}
BACKENDS = pytest.mark.parametrize("backend", list(VALIDATE))


def _schema(annotation: Any) -> type:
    bases: tuple[Any, ...] = (Protocol,)
    return type("S", bases, {"__annotations__": {"a": annotation}})


@pytest.mark.parametrize("bits", [0, 4, 12, 128, True, 64.0, "64"])
def test_bits_takes_a_width_of_a_signed_integer_dtype(bits: Any):
    with pytest.raises(ValueError, match="Bits takes 8, 16, 32 or 64"):
        Bits(bits)


def test_markers_are_equal_by_value():
    assert Bits(32) == Bits(32)
    assert Bits(32) != Bits(64)
    assert Naive() == Naive()
    assert Naive() != Aware()
    assert repr(Bits(32)) == "Bits(32)"
    assert repr(Naive()) == "Naive()"


@BACKENDS
@pytest.mark.parametrize(
    "annotation, message",
    [
        (Annotated[float, Bits(32)], "Bits(32) can only be used on int, not float"),
        (Annotated[str, Naive()], "Naive() can only be used on datetime, not str"),
        (Annotated[date, Aware()], "Aware() can only be used on datetime, not date"),
        (Annotated[datetime, Naive(), Aware()], "Naive() and Aware() cannot be used together"),
        (Annotated[int, Bits(32), Bits(64)], "Bits(32) and Bits(64) cannot be used together"),
        (Annotated[int | str, Bits(32)], "Bits(32) cannot be used on a union yet"),
        (Int32 | str, "Bits(32) cannot be used on a union yet"),
        (list[Int32], "Bits(32) cannot be used inside list and struct columns yet"),
        (list[NaiveDatetime], "Naive() cannot be used inside list and struct columns yet"),
    ],
    ids=str,
)
def test_misplaced_marker_fails_when_the_schema_is_read(
    backend: str, annotation: Any, message: str
):
    with pytest.raises(ValidationError, match=f"^Column 'a': {re.escape(message)}"):
        VALIDATE[backend](_schema(annotation), {"a": []})


class Inner(Protocol):
    b: Int32


@BACKENDS
def test_marker_on_a_struct_field_fails_when_the_schema_is_read(backend: str):
    with pytest.raises(
        ValidationError, match=r"Bits\(32\) cannot be used inside list and struct columns yet"
    ):
        VALIDATE[backend](_schema(Inner), {"a": []})
