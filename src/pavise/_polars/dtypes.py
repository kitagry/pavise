"""Mapping between Python types in schemas and polars dtypes."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import polars as pl

from pavise._annotations import DtypeMarker, literal_base_type
from pavise._errors import dtype_class_error
from pavise.types import Aware, Bits


@dataclass
class TypeChecker:
    """Type checker with both dtype-level and value-level validation."""

    dtype: Callable  # Check dtype
    value: Callable[[object], bool]  # Check individual values


def _is_numpy_scalar(value: object, kind: str) -> bool:
    """
    Whether ``value`` is a numpy scalar of ``kind`` ("integer", "floating" or "bool_"), which
    pandas reads as a value of that type. numpy is optional with polars, and a value cannot be
    a numpy scalar unless numpy is imported, so it is not imported here.
    """
    np = sys.modules.get("numpy")
    # np.timedelta64 subclasses np.signedinteger, while a duration is no int
    return (
        np is not None
        and isinstance(value, getattr(np, kind))
        and not isinstance(value, np.timedelta64)
    )


TYPE_CHECKERS = {
    int: TypeChecker(
        dtype=lambda dtype: (
            dtype
            in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)
        ),
        # np.bool_ is no np.integer, as bool is no int here
        value=lambda x: (
            (isinstance(x, int) and not isinstance(x, bool)) or _is_numpy_scalar(x, "integer")
        ),
    ),
    float: TypeChecker(
        dtype=lambda dtype: dtype in (pl.Float32, pl.Float64),
        # As a float column rejects an int column, which coerce converts (but not in a union)
        value=lambda x: isinstance(x, float) or _is_numpy_scalar(x, "floating"),
    ),
    str: TypeChecker(
        dtype=lambda dtype: dtype == pl.Utf8,
        value=lambda x: isinstance(x, str),
    ),
    bool: TypeChecker(
        dtype=lambda dtype: dtype == pl.Boolean,
        value=lambda x: isinstance(x, bool) or _is_numpy_scalar(x, "bool_"),
    ),
    datetime: TypeChecker(
        # Equal to every Datetime, whatever its time unit and time zone
        dtype=lambda dtype: dtype == pl.Datetime,
        value=lambda x: isinstance(x, datetime),
    ),
    date: TypeChecker(
        dtype=lambda dtype: dtype == pl.Date,
        # datetime is a subclass of date, while a date column rejects a datetime column
        value=lambda x: isinstance(x, date) and not isinstance(x, datetime),
    ),
    timedelta: TypeChecker(
        dtype=lambda dtype: dtype == pl.Duration,
        value=lambda x: isinstance(x, timedelta),
    ),
    Any: TypeChecker(
        dtype=lambda _: True,
        value=lambda _: True,
    ),
}

# Mapping from Python type to polars dtype for creating empty DataFrames
TYPE_TO_DTYPE = {
    int: pl.Int64(),
    float: pl.Float64(),
    str: pl.Utf8(),
    bool: pl.Boolean(),
    datetime: pl.Datetime(),
    date: pl.Date(),
    timedelta: pl.Duration(),
    Any: pl.Utf8(),
}


_SIGNED_INTEGERS = {8: pl.Int8(), 16: pl.Int16(), 32: pl.Int32(), 64: pl.Int64()}


def marker_fits(marker: DtypeMarker, dtype: pl.DataType) -> bool:
    """Whether ``dtype``, already of the marker's type (int or datetime), fits the marker."""
    if isinstance(marker, Bits):
        return dtype == _SIGNED_INTEGERS[marker.bits]
    time_zone = getattr(dtype, "time_zone", None)
    return (time_zone is not None) == isinstance(marker, Aware)


def marker_dtype(marker: DtypeMarker) -> pl.DataType:
    """The dtype a column of the marker is built in, as TYPE_TO_DTYPE gives for its type."""
    if isinstance(marker, Bits):
        return _SIGNED_INTEGERS[marker.bits]
    # A time zone of its own would be guessed; UTC is the one without offsets
    return pl.Datetime(time_zone="UTC") if isinstance(marker, Aware) else pl.Datetime()


def dtype_passes(dtype: pl.DataType, base_type: Any, marker: DtypeMarker | None) -> bool:
    """Whether validation accepts ``dtype`` for a column of a Python type and its marker."""
    if not TYPE_CHECKERS[base_type].dtype(dtype):
        return False
    return marker is None or marker_fits(marker, dtype)


def declared_dtype(base_type: Any, marker: DtypeMarker | None) -> pl.DataType:
    """The dtype of a column of a Python type, narrowed by its marker."""
    return TYPE_TO_DTYPE[base_type] if marker is None else marker_dtype(marker)


def is_dtype_annotation(base_type: Any) -> bool:
    """Whether an annotation is a polars dtype, as a class (pl.Int64) or instance (pl.List(...))."""
    return isinstance(base_type, pl.DataType) or (
        isinstance(base_type, type) and issubclass(base_type, pl.DataType)
    )


def dtype_name(base_type: Any) -> str:
    """Name a Python type or polars dtype annotation for error messages."""
    return getattr(base_type, "__name__", str(base_type))


def type_names(types: tuple[Any, ...]) -> str:
    """Name the types of a union or Literal for error messages, as ``str | int``."""
    return " | ".join(dtype_name(t) for t in types)


def dtype_for_type(
    base_type: Any, column: str | None = None, path: str | None = None
) -> pl.DataType:
    """
    Get the polars dtype of an empty column for a scalar annotation.

    Raises:
        ValidationError: naming ``column`` and ``path``, for a dtype class that needs arguments
    """
    # Union types (represented as tuple) use the first type
    if isinstance(base_type, tuple):
        base_type = base_type[0]
    base_type = literal_base_type(base_type)
    if isinstance(base_type, pl.DataType):
        return base_type
    if isinstance(base_type, type) and issubclass(base_type, pl.DataType):
        try:
            return base_type()
        except TypeError:
            # Such as Enum, List, Struct and Array, which need categories, an inner dtype or
            # fields that the class alone does not tell
            raise dtype_class_error(base_type, column, path=path) from None
    return TYPE_TO_DTYPE.get(base_type, pl.Utf8())
