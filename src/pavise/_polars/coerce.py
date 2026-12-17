"""Conversion of DataFrame columns to the types their schema declares, without losing values."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
from typing import Any, Literal, get_args, get_origin

import polars as pl

from pavise._annotations import (
    SchemaColumn,
    dataframe_columns,
    literal_base_type,
    marked_type_name,
    nested_column_field,
)
from pavise._errors import ErrorCollector
from pavise._polars.dtypes import (
    TYPE_CHECKERS,
    TYPE_TO_DTYPE,
    declared_dtype,
    dtype_name,
    dtype_passes,
    is_dtype_annotation,
)
from pavise._polars.nested import nested_dtype
from pavise._polars.validation import (
    all_null_fits,
    all_null_series,
    is_all_null,
    literal_dtype_fits,
)
from pavise._polars.validator_impl import get_invalid_samples, invalid_values
from pavise.exceptions import ValidationError


def coerce_dataframe(df: pl.DataFrame, schema: type, errors: ErrorCollector) -> pl.DataFrame:
    """
    Convert the columns that fail the schema's type check to the declared types.

    Raises:
        ValidationError: If converting a column would change some of its values, when
            ``errors`` fails fast; otherwise the error is kept in ``errors``
    """
    df_schema = df.schema
    converted = []
    for col_name, column in dataframe_columns(schema).items():
        if col_name not in df_schema:
            continue
        series = df.get_column(col_name)
        if column.nested:
            # A List or Struct column of only nulls loses no values in its declared dtype
            if is_all_null(series):
                try:
                    dtype = nested_dtype(nested_column_field(schema, col_name, column))
                except ValidationError:
                    # A dtype class inside it, such as Enum, cannot be created without its
                    # arguments, so validation reports the column as it is
                    continue
                if series.dtype != dtype:
                    converted.append(all_null_series(col_name, series.len(), dtype))
            continue
        null_dtype = _all_null_dtype(series, column)
        if null_dtype is not None:
            converted.append(all_null_series(col_name, series.len(), null_dtype))
            continue
        target = _target_dtype(series.dtype, column)
        if target is not None:
            with errors.check(col_name):
                converted.append(_convert(series, *target))
    return df.with_columns(converted) if converted else df


def _all_null_dtype(series: pl.Series, column: SchemaColumn) -> pl.DataType | None:
    """The declared dtype for a column of only nulls of another type, which has no values to
    lose, or None to leave the column to the other conversions."""
    if not is_all_null(series):
        return None
    # A Literal column validation accepts as it is (an Enum, or Int64 for Literal["a", 1]) is
    # left in its dtype rather than rebuilt in the type of the first value
    if get_origin(column.base_type) is Literal:
        allowed_values = get_args(column.base_type)
        required = not column.nullable and None not in allowed_values
        if literal_dtype_fits(series.dtype, allowed_values, required):
            return None
    base_type = literal_base_type(column.base_type)
    if is_dtype_annotation(base_type):
        return None if series.dtype == base_type else _annotated_dtype(base_type)
    if isinstance(base_type, tuple):
        # No member's dtype can be chosen for the nulls, so they get the dtype polars gives a
        # column without values
        return None if all_null_fits(series, base_type) else pl.Null()
    if base_type not in TYPE_TO_DTYPE or dtype_passes(series.dtype, base_type, column.marker):
        return None
    # Rebuilt even for a required column: validation checks the dtype before the nulls, so
    # only in the declared dtype does it report the nulls that make the column invalid
    return declared_dtype(base_type, column.marker)


def _annotated_dtype(base_type: Any) -> pl.DataType | None:
    """The dtype a polars dtype annotation declares, or None for a class that needs arguments
    to make one (pl.Enum, pl.List, pl.Struct, pl.Array), which only validation can judge."""
    if not isinstance(base_type, type):
        return base_type
    try:
        return base_type()
    except TypeError:
        return None


def _convert(series: pl.Series, dtype: pl.DataType, type_name: str) -> pl.Series:
    """Convert the column to ``dtype``, raising if a value would change."""
    converted = series.cast(dtype, strict=False)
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
            f"cannot coerce {series.dtype} to {type_name} without losing values",
            samples,
            total_invalid,
            repr,
            check="coerce",
            failures=invalid_values(series, lost),
        )
    return converted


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
        if dtype == base_type:
            return None
        target = _annotated_dtype(base_type)
        if target is None or not (dtype == pl.Null or _convertible(dtype, target)):
            return None
        return target, dtype_name(base_type)

    if isinstance(base_type, tuple) or base_type not in _SOURCES:
        return None
    marker = column.marker
    if dtype_passes(dtype, base_type, marker):
        return None
    target = declared_dtype(base_type, marker)
    if (
        base_type is datetime
        and dtype != pl.Null
        and _has_time_zone(dtype) != _has_time_zone(target)
    ):
        # Adding or dropping a time zone would change what the values mean, and polars takes
        # dates to be in UTC
        return None
    if dtype == pl.Null or _SOURCES[base_type](dtype) or TYPE_CHECKERS[base_type].dtype(dtype):
        return target, marked_type_name(base_type, marker)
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
