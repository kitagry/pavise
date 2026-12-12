"""Conversion of DataFrame columns to the types their schema declares, without losing values."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import polars as pl

from pavise._annotations import SchemaColumn, dataframe_columns, literal_base_type
from pavise._polars.dtypes import (
    TYPE_CHECKERS,
    TYPE_TO_DTYPE,
    dtype_name,
    is_dtype_annotation,
)
from pavise._polars.validator_impl import get_invalid_samples
from pavise.exceptions import ValidationError


@dataclass(frozen=True)
class Conversion:
    """A column to convert, decided from its dtype alone so LazyFrames need not collect."""

    column: str
    dtype: pl.DataType
    type_name: str

    def apply(self, series: pl.Series) -> pl.Series:
        """Convert the column, raising if a value would change."""
        converted = series.cast(self.dtype, strict=False)
        if series.dtype == pl.Null:
            return converted
        # polars casts fractions and out-of-range floats without raising, so a value is kept
        # only if converting it back gives it again. Failed casts give null instead.
        back = converted.cast(series.dtype, strict=False)
        lost = series.is_not_null() & (back.is_null() | (back != series)).fill_null(True)
        if lost.any():
            samples, total_invalid = get_invalid_samples(series, lost)
            raise ValidationError.new_with_samples(
                series.name,
                f"cannot coerce {series.dtype} to {self.type_name} without losing values",
                samples,
                total_invalid,
                repr,
            )
        return converted


def conversions(df_schema: pl.Schema, schema: type) -> list[Conversion]:
    """The conversions that give the columns of ``df_schema`` the types ``schema`` declares."""
    result = []
    for col_name, column in dataframe_columns(schema).items():
        if column.nested or col_name not in df_schema:
            continue
        target = _target_dtype(df_schema[col_name], column)
        if target is not None:
            result.append(Conversion(col_name, *target))
    return result


def coerce_dataframe(df: pl.DataFrame, schema: type) -> pl.DataFrame:
    """
    Convert the columns that fail the schema's type check to the declared types.

    Raises:
        ValidationError: If converting a column would change some of its values
    """
    planned = conversions(df.schema, schema)
    if not planned:
        return df
    return df.with_columns(c.apply(df.get_column(c.column)) for c in planned)


def coerce_lazyframe(lf: pl.LazyFrame, schema: type) -> pl.LazyFrame:
    """Add the conversions to the plan; values that would change raise when it is collected."""
    planned = conversions(lf.collect_schema(), schema)
    if not planned:
        return lf
    return lf.with_columns(
        pl.col(c.column).map_batches(c.apply, return_dtype=c.dtype) for c in planned
    )


def _is_number(dtype: pl.DataType) -> bool:
    return dtype.is_numeric() or dtype == pl.Boolean


def _is_categorical(dtype: pl.DataType) -> bool:
    return isinstance(dtype, (pl.Categorical, pl.Enum))


def _is_temporal(dtype: pl.DataType) -> bool:
    return dtype in (pl.Date, pl.Datetime)


def _has_time_zone(dtype: pl.DataType) -> bool:
    return isinstance(dtype, pl.Datetime) and dtype.time_zone is not None


# The source dtypes converted to each type; anything else is left for validation to report.
_SOURCES: dict[Any, Callable[[pl.DataType], bool]] = {
    int: _is_number,
    float: _is_number,
    bool: _is_number,
    str: _is_categorical,
    datetime: lambda dtype: dtype == pl.Date,
    date: lambda dtype: isinstance(dtype, pl.Datetime) and not _has_time_zone(dtype),
}

# Kinds of dtype converted into each other for an annotated dtype, if no value changes
_KINDS: tuple[Callable[[pl.DataType], bool], ...] = (
    _is_number,
    _is_temporal,
    lambda dtype: isinstance(dtype, pl.Duration),
)


def _target_dtype(dtype: pl.DataType, column: SchemaColumn) -> tuple[pl.DataType, str] | None:
    """The dtype to convert a column of ``dtype`` to and its name, or None to leave it."""
    base_type = literal_base_type(column.base_type)

    if is_dtype_annotation(base_type):
        target = base_type() if isinstance(base_type, type) else base_type
        if dtype == base_type or not (dtype == pl.Null or _convertible(dtype, target)):
            return None
        return target, dtype_name(base_type)

    if isinstance(base_type, tuple) or base_type not in _SOURCES:
        return None
    if TYPE_CHECKERS[base_type].dtype(dtype):
        return None
    if dtype == pl.Null or _SOURCES[base_type](dtype):
        return TYPE_TO_DTYPE[base_type], base_type.__name__
    return None


def _convertible(source: pl.DataType, target: pl.DataType) -> bool:
    """Whether a column of ``source`` may be converted to an annotated ``target`` dtype."""
    if target == pl.String:
        return _is_categorical(source)
    if _is_temporal(source) and _is_temporal(target):
        # polars takes dates and naive datetimes to be in UTC, and dates of datetimes in UTC;
        # assuming a time zone changes what the values mean.
        return _has_time_zone(source) == _has_time_zone(target)
    return any(kind(source) and kind(target) for kind in _KINDS)
