"""Tests that polars union members read numpy scalars as pandas does."""

from typing import Protocol

import polars as pl
import pytest

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame

np = pytest.importorskip("numpy")


class IntOrStr(Protocol):
    a: int | str


class IntOrFloat(Protocol):
    a: int | float


class FloatOrStr(Protocol):
    a: float | str


class BoolOrStr(Protocol):
    a: bool | str


@pytest.mark.parametrize(
    ("schema", "value"),
    [
        (IntOrStr, np.int64(1)),
        (IntOrStr, np.uint8(1)),
        (IntOrFloat, np.int32(1)),
        (IntOrFloat, np.float32(1.5)),
        (FloatOrStr, np.float64(1.5)),
        (BoolOrStr, np.bool_(True)),
    ],
)
def test_union_accepts_numpy_scalars_of_its_members(schema: type, value: object):
    """numpy scalars are values of their type, as pandas reads them"""
    df = pl.DataFrame(
        {"a": pl.Series([value, "x" if schema is not IntOrFloat else 2], dtype=pl.Object)}
    )

    assert DataFrame[schema](df).height == 2


@pytest.mark.parametrize(
    ("schema", "value"),
    [
        (IntOrStr, np.bool_(True)),
        (IntOrStr, np.timedelta64(5, "D")),
        (FloatOrStr, np.int64(1)),
    ],
)
def test_union_rejects_numpy_scalars_its_members_reject(schema: type, value: object):
    df = pl.DataFrame({"a": pl.Series([value, "x"], dtype=pl.Object)})

    with pytest.raises(ValidationError, match="^Column 'a': expected"):
        DataFrame[schema](df)
