"""Conversion of DataFrame columns to the types their schema declares, without losing values."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, get_args, get_origin

import numpy as np
import pandas as pd

from pavise._annotations import (
    INDEX_COLUMN_NAME,
    SchemaColumn,
    dataframe_columns,
    literal_base_type,
    marked_type_name,
    nested_column_field,
)
from pavise._errors import ErrorCollector
from pavise._pandas.markers import marker_fits
from pavise._pandas.nested import nested_dtype
from pavise._pandas.validation import (
    TYPE_CHECKERS,
    all_null_fits,
    all_null_like,
    declared_dtype,
    is_all_null,
    literal_all_null_fits,
)
from pavise._pandas.validator_impl import get_invalid_samples, invalid_values
from pavise.exceptions import ValidationError


def coerce_dataframe(df: pd.DataFrame, schema: type, errors: ErrorCollector) -> pd.DataFrame:
    """
    Convert the columns that fail the schema's type check to the declared types.

    Columns that already pass, and columns that cannot be converted without losing values
    in a way coercion covers, are left for validation to report.

    Raises:
        ValidationError: If converting a column would change some of its values, when
            ``errors`` fails fast; otherwise the error is kept in ``errors``
    """
    converted: dict[str, pd.Series] = {}
    for col_name, column in dataframe_columns(schema).items():
        if col_name == INDEX_COLUMN_NAME or col_name not in df.columns:
            continue
        # Validation reports a duplicated name; there is no single column to convert.
        if len(df.columns.get_indexer_for([col_name])) > 1:
            continue
        if column.nested:
            nested = _all_null_nested(df[col_name], schema, col_name, column)  # type: ignore[arg-type]
            if nested is not None:
                converted[col_name] = nested
            continue
        with errors.check(col_name):
            series = _coerce_column(df[col_name], column)  # type: ignore[arg-type]
            if series is not None:
                converted[col_name] = series
    if not converted:
        return df
    # Set the columns one by one rather than through DataFrame.assign, whose keyword
    # arguments cannot name a column "self".
    result = df.copy(deep=False)
    for col_name, series in converted.items():
        result[col_name] = series
    return result


def _all_null_nested(
    series: pd.Series, schema: type, col_name: str, column: SchemaColumn
) -> pd.Series | None:
    """A List or Struct column of only nulls rebuilt in its declared dtype, which loses no
    values, or None to leave the column as it is."""
    if not is_all_null(series):
        return None
    dtype = nested_dtype(nested_column_field(schema, col_name, column))
    if series.dtype == dtype:
        return None
    return pd.Series(pd.array([None] * len(series), dtype=dtype), index=series.index, name=col_name)


def _literal_fits_all_null(series: pd.Series, column: SchemaColumn) -> bool:
    """Whether validation accepts a Literal column of only nulls as it is, which is then left
    in its dtype rather than rebuilt in the type of the first value."""
    if get_origin(column.base_type) is not Literal or not is_all_null(series):
        return False
    allowed_values = get_args(column.base_type)
    required = not column.nullable and None not in allowed_values
    return literal_all_null_fits(series, allowed_values, required)


def _all_null_extension_dtype(
    series: pd.Series, dtype: Any, column: SchemaColumn
) -> pd.Series | None:
    """A column of only nulls rebuilt in the ExtensionDtype it is declared with, which loses no
    values, or None if it is declared otherwise, holds values or has that dtype already."""
    if not isinstance(dtype, pd.api.extensions.ExtensionDtype) or series.dtype == dtype:
        return None
    # A required column holding nulls cannot be made valid; validation reports its nulls
    if not is_all_null(series) or (not column.nullable and len(series) > 0):
        return None
    try:
        rebuilt = pd.Series(
            pd.array([None] * len(series), dtype=dtype), index=series.index, name=series.name
        )
    except (TypeError, ValueError):
        # A dtype that cannot hold nulls, such as interval[int64] or Sparse[int64, 0]
        return None
    # Sparse[bool, False] turns the nulls into its fill value, which would change the values
    return rebuilt if is_all_null(rebuilt) else None


def _coerce_column(series: pd.Series, column: SchemaColumn) -> pd.Series | None:
    """The column converted to its declared type, or None to leave it as it is."""
    if _literal_fits_all_null(series, column):
        return None
    base_type = literal_base_type(column.base_type)

    if isinstance(base_type, type) and issubclass(base_type, pd.api.extensions.ExtensionDtype):
        # Validation accepts any instance of a dtype class, such as pyarrow strings
        if type(series.dtype) is base_type:
            return None
        try:
            # Read as its default instance, as make_empty() does
            base_type = base_type()
        except TypeError:
            # Such as DatetimeTZDtype, ArrowDtype and PeriodDtype, which need a time zone, an
            # Arrow type or a frequency: no dtype can be chosen, so validation reports it
            return None
    rebuilt = _all_null_extension_dtype(series, base_type, column)
    if rebuilt is not None:
        return rebuilt
    if isinstance(base_type, pd.api.extensions.ExtensionDtype):
        if series.dtype == base_type:
            return None
        return _coerce_to_extension_dtype(series, base_type)

    if isinstance(base_type, tuple):
        # No member's dtype can be chosen for the nulls, so they get the dtype pandas gives a
        # column without values
        if is_all_null(series) and not all_null_fits(series, base_type):
            return all_null_like(series, "object")
        return None
    if base_type is Any or base_type not in TYPE_CHECKERS:
        return None
    checker = TYPE_CHECKERS[base_type]
    marker = column.marker
    if checker.dtype(series) and (marker is None or marker_fits(marker, series.dtype)):
        return None
    if not column.nullable and series.isna().any():
        # Converting cannot make it valid; validation tells that it holds nulls.
        return None
    target = declared_dtype(base_type, marker, column.nullable)
    if is_all_null(series):
        # No values to lose: the column is empty or all null, whatever dtype it was given
        return all_null_like(series, target)
    if base_type is datetime and checker.dtype(series):
        # Of the wrong time zone: adding or dropping one would change what the values mean
        return None

    inferred = _inferred(series)
    if base_type in (int, float, bool):
        return _coerce_number(
            series, inferred, pd.api.types.pandas_dtype(target), marked_type_name(base_type, marker)
        )
    # Python objects of the declared type become its dtype, and strings are never parsed.
    return inferred if checker.dtype(inferred) else None


def _inferred(series: pd.Series) -> pd.Series:
    """The column in the dtype its values infer to, if it holds Python objects or categories."""
    if series.dtype == object or isinstance(series.dtype, pd.CategoricalDtype):
        objects = _objects(series)
        inferred = objects.infer_objects()
        # infer_objects keeps bools with nulls as objects, while boolean holds them.
        if inferred.dtype == object and pd.api.types.infer_dtype(inferred) == "boolean":
            return inferred.astype("boolean")
        if inferred.dtype == np.float64 and objects.isna().any():
            # infer_objects gives ints with nulls float64, which rounds those beyond 2**53
            ints = _masked_ints(objects)
            return inferred if ints is None else ints
        return inferred
    return series


def _masked_ints(objects: pd.Series) -> pd.Series | None:
    """Python ints with None as Int64 (UInt64 beyond its range), or None if they are not
    such ints or neither dtype holds them."""
    # "integer" leaves out bools and floats, which infer as "mixed-integer" and the like
    if pd.api.types.infer_dtype(objects, skipna=True) != "integer":
        return None
    for dtype in ("Int64", "UInt64"):
        try:
            return objects.astype(dtype)
        except (OverflowError, TypeError, ValueError):
            continue
    return None


def _objects(series: pd.Series) -> pd.Series:
    """The column as Python objects, with None for its nulls."""
    objects = series.astype(object)
    # pd.NA, as in an Int64 column turned into objects, keeps infer_objects from inferring the
    # dtype and raises when compared, while None does neither.
    return objects.where(objects.notna(), None)


def _coerce_to_extension_dtype(
    series: pd.Series, dtype: pd.api.extensions.ExtensionDtype
) -> pd.Series | None:
    inferred = _inferred(series)
    if isinstance(dtype, pd.DatetimeTZDtype):
        # A naive column would have to assume a time zone, which changes what its values mean.
        if not isinstance(inferred.dtype, pd.DatetimeTZDtype):
            return None
        converted = inferred.astype(dtype)
        lost = (converted.astype(inferred.dtype) != inferred) & inferred.notna()
        _raise_if_lost(series, lost.to_numpy(dtype=bool), str(dtype))
        return converted
    if _numpy_dtype(dtype) is not None:
        return _coerce_number(series, inferred, dtype, str(dtype))
    if isinstance(dtype, pd.StringDtype):
        # Strings keep their values in any string dtype; other objects are never turned into
        # strings, as numbers are not
        if pd.api.types.infer_dtype(inferred, skipna=True) in ("string", "empty"):
            return inferred.astype(dtype)
    return None


def _numpy_dtype(dtype: Any) -> np.dtype | None:
    """The numpy dtype of a numeric or bool dtype, masked ones included, or None."""
    if isinstance(dtype, np.dtype):
        return dtype if dtype.kind in "biuf" else None
    numpy_dtype = getattr(dtype, "numpy_dtype", None)
    if isinstance(numpy_dtype, np.dtype) and numpy_dtype.kind in "biuf":
        return numpy_dtype
    return None


def _coerce_number(
    original: pd.Series, series: pd.Series, target: Any, type_name: str
) -> pd.Series | None:
    """
    Convert a numeric or bool column to ``target``, raising if a value would change.

    ``original`` is the column as given, reported in the error; ``series`` is it with the
    dtype its values infer to.
    """
    source_dtype = _numpy_dtype(series.dtype)
    target_dtype = _numpy_dtype(target)
    if source_dtype is None or target_dtype is None:
        return None
    na = series.isna().to_numpy(dtype=bool)
    values = series.to_numpy(dtype=source_dtype, na_value=0)
    # numpy casts out-of-range values and fractions without raising, so a value is kept
    # only if converting it back gives it again.
    with np.errstate(invalid="ignore", over="ignore"):
        converted = values.astype(target_dtype)
        lost = converted.astype(source_dtype) != values
    # int64 and uint64 wrap into each other and back, keeping only the bits.
    lost |= (converted < 0) != (values < 0)
    if original.dtype == object or isinstance(original.dtype, pd.CategoricalDtype):
        # infer_objects gives ints mixed with floats float64, which rounds those beyond
        # 2**53, so compare with the Python objects as given.
        # to_numpy(dtype=object) of a categorical goes through float64 as well.
        lost |= converted.astype(object) != _objects(original).to_numpy()
    _raise_if_lost(original, lost & ~na, type_name)
    result = pd.Series(converted, index=series.index, name=series.name).astype(target)
    return result.mask(na) if na.any() else result


def _raise_if_lost(series: pd.Series, lost: np.ndarray, type_name: str) -> None:
    if not lost.any():
        return
    mask = pd.Series(lost, index=series.index)
    samples, total_invalid = get_invalid_samples(series, mask)
    raise ValidationError.new_with_samples(
        str(series.name),
        f"cannot coerce {series.dtype} to {type_name} without losing values",
        samples,
        total_invalid,
        repr,
        check="coerce",
        failures=invalid_values(series, mask),
    )
