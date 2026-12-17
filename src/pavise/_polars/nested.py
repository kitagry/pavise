"""Validation of List and Struct columns for polars."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any, Literal, NoReturn, get_args, get_origin

import polars as pl

from pavise._annotations import (
    Field,
    ListOf,
    Scalar,
    StructOf,
    format_field,
    literal_types,
    nested_error,
    nested_path,
    nested_violation_error,
    scalar_types,
)
from pavise._errors import ErrorCollector
from pavise._polars.dtypes import (
    TYPE_CHECKERS,
    dtype_for_type,
    is_dtype_annotation,
    type_names,
)
from pavise._polars.validator_impl import (
    BOUND_VALIDATORS,
    MAX_SAMPLE_SIZE,
    column_values,
    find_violation,
    is_in_values,
    require_orderable_dtype,
)
from pavise._violation import Violation, check_name, with_length
from pavise.exceptions import ValidationError
from pavise.validators import MaxLen, MinLen


def check_nested_dtype(
    field: Field, dtype: pl.DataType, column_name: str, strict: bool, errors: ErrorCollector
) -> None:
    """
    Check a List or Struct column's dtype against its annotation, level by level.

    When ``errors`` does not fail fast, each path is checked on its own, as columns are, and
    the paths of the wrong type are kept in ``errors.failed_paths``.
    """
    if dtype == pl.Null and not field.nullable:
        # As for a scalar column: a column of pl.Null, even without rows, has no dtype to
        # hold the declared type, so only an optional one takes it (#239)
        error = nested_error(
            f"expected {format_field(field)}, got {dtype}", column_name, column_name, "dtype"
        )
        return errors.reject(error, column_name, column_name)
    _check_dtype(field, dtype, column_name, column_name, strict, errors)


def _check_dtype(
    field: Field,
    dtype: pl.DataType,
    column_name: str,
    path: str,
    strict: bool,
    errors: ErrorCollector,
) -> None:
    # polars infers Null from nulls and empty lists alone; whether nulls are allowed is
    # checked on the values
    if dtype == pl.Null:
        return

    node = field.node
    if isinstance(node, ListOf):
        if not isinstance(dtype, (pl.List, pl.Array)):
            error = nested_error(
                f"expected {format_field(field)}, got {dtype}", column_name, path, "dtype"
            )
            return errors.reject(error, column_name, path)
        _check_dtype(node.element, dtype.inner, column_name, f"{path}[]", strict, errors)  # type: ignore[arg-type]
    elif isinstance(node, StructOf):
        if not isinstance(dtype, pl.Struct):
            error = nested_error(
                f"expected {format_field(field)}, got {dtype}", column_name, path, "dtype"
            )
            return errors.reject(error, column_name, path)
        actual = {f.name: f.dtype for f in dtype.fields}
        for name, sub in node.fields.items():
            if name not in actual:
                if sub.not_required:
                    continue
                error = nested_error(
                    f"missing struct field '{name}' (found fields: {list(actual)})",
                    column_name,
                    path,
                    "missing",
                )
                errors.reject(error, column_name, f"{path}.{name}")
                continue
            _check_dtype(sub, actual[name], column_name, f"{path}.{name}", strict, errors)  # type: ignore[arg-type]
        extra = sorted(set(actual) - set(node.fields))
        if strict and extra:
            error = nested_error(
                f"Strict mode: unexpected struct fields {extra}", column_name, path, "strict"
            )
            errors.reject(error, column_name)
    else:
        with errors.check(column_name, path):
            _check_scalar_dtype(field, dtype, column_name, path)


def _check_scalar_dtype(field: Field, dtype: pl.DataType, column_name: str, path: str) -> None:
    assert isinstance(field.node, Scalar)
    expected = scalar_types(field.node.type)
    if is_dtype_annotation(expected[0]):
        matches = dtype == expected[0]
    else:
        # A Literal of values of several types takes the dtype of any of them, as a union does
        matches = any(t in TYPE_CHECKERS and TYPE_CHECKERS[t].dtype(dtype) for t in expected)
        if not matches and all(t not in TYPE_CHECKERS for t in expected):
            raise nested_error(f"unsupported type: {type_names(expected)}", column_name, path)

    if not matches:
        raise nested_error(
            f"expected {type_names(expected)}, got {dtype}", column_name, path, "dtype"
        )

    # Orderability depends only on the dtype, so reject it before LazyFrame.collect()
    for validator in field.validators:
        if isinstance(validator, BOUND_VALIDATORS):
            try:
                require_orderable_dtype(dtype, validator, column_name)
            except ValidationError as e:
                raise e._with_path(nested_path(column_name, path)) from e


def check_nested_values(
    field: Field, series: pl.Series, column_name: str, errors: ErrorCollector
) -> None:
    """Reject nulls that are not Optional, values outside a Literal and values that fail
    validators, at every level, except below the paths in ``errors.failed_paths``."""

    def rows() -> pl.Series:
        return pl.Series(range(series.len()), dtype=pl.UInt32)

    _check_values(field, series, rows, series, column_name, column_name, errors)


def _filtered_rows(rows: Callable[[], pl.Series], keep: pl.Series) -> Callable[[], pl.Series]:
    return lambda: rows().filter(keep)


def _element_rows(rows: Callable[[], pl.Series], lengths: pl.Series) -> Callable[[], pl.Series]:
    def element_rows() -> pl.Series:
        non_empty = lengths > 0
        # Series.repeat_by only exists since polars 1.27, so go through the expression
        return (
            pl.DataFrame({"row": rows().filter(non_empty), "length": lengths.filter(non_empty)})
            .select(pl.col("row").repeat_by("length").explode())
            .to_series()
        )

    return element_rows


def _raise_for_rows(
    message: str,
    rows: pl.Series,
    column: pl.Series,
    column_name: str,
    path: str,
    check: str,
    invalid: pl.Series | None = None,
) -> NoReturn:
    """
    Raise for the values found in ``rows``, showing the whole rows as samples.

    ``invalid`` holds the values that failed, one per row, for the failure cases; they are
    null values if not given.
    """
    invalid_rows = rows.unique(maintain_order=True)
    sample_rows = invalid_rows.head(MAX_SAMPLE_SIZE)
    samples: list[tuple[Any, ...]] = list(
        zip(sample_rows.to_list(), column.gather(sample_rows).to_list())
    )

    def failures() -> list[tuple[Any, Any]]:
        values = [None] * rows.len() if invalid is None else invalid.to_list()
        return list(zip(rows.to_list(), values))

    raise ValidationError.new_with_samples(
        column_name,
        message,
        samples,
        invalid_rows.len(),
        path=nested_path(column_name, path),
        check=check,
        failures=failures,
    )


def _check_values(
    field: Field,
    values: pl.Series,
    rows: Callable[[], pl.Series],
    column: pl.Series,
    column_name: str,
    path: str,
    errors: ErrorCollector,
) -> bool:
    """
    Check nulls of ``values``, the values found at ``path``.

    ``rows`` builds the column row each value comes from, so errors can show the whole row.
    Only errors call it, because building it costs more than checking the values.

    Returns whether the type, nulls and Literal values at ``path`` and below all passed.
    """
    if errors.path_failed(column_name, path):
        return False
    is_null = values.is_null()
    if is_null.any():
        if not field.nullable:
            # As in a column, nulls leave out the validators here, but not the values below
            with errors.check(column_name, path):
                _raise_for_rows(
                    "is non-optional but contains null values",
                    rows().filter(is_null),
                    column,
                    column_name,
                    path,
                    "nullable",
                )
        values = values.filter(~is_null)
        rows = _filtered_rows(rows, ~is_null)
    # map_elements cannot infer a dtype from no values, so validators would fail on them
    if values.dtype == pl.Null or values.is_empty():
        return not errors.path_failed(column_name, path)

    node = field.node
    if isinstance(values.dtype, pl.Array):
        values = values.cast(pl.List(values.dtype.inner))

    passed_below = True
    if isinstance(node, ListOf):
        lengths = values.list.len()
        # Exploding an empty list yields a null, so leave empty lists out. Filtering costs
        # several times the explode, so skip it when there is none.
        non_empty = values.filter(lengths > 0) if lengths.min() == 0 else values
        elements = non_empty.explode()
        element_rows = _element_rows(rows, lengths)
        passed_below = _check_values(
            node.element, elements, element_rows, column, column_name, f"{path}[]", errors
        )
    elif isinstance(node, StructOf):
        # Series.struct.field reads a name like "^a$" as a pattern, so look fields up here
        fields = values.struct.unnest()
        for name, sub in node.fields.items():
            sub_path = f"{path}.{name}"
            if name in fields.columns:
                field_values = column_values(fields, name)
                passed = _check_values(
                    sub, field_values, rows, column, column_name, sub_path, errors
                )
            else:
                passed = not errors.path_failed(column_name, sub_path)
            passed_below = passed_below and passed
    elif get_origin(node.type) is Literal and not errors.path_failed(column_name, path):
        allowed = get_args(node.type)
        invalid = ~is_in_values(values, _literal_values_of_dtype(allowed, values.dtype))
        if invalid.any():
            with errors.check(column_name, path):
                _raise_for_rows(
                    f"expected one of {allowed}, got invalid values",
                    rows().filter(invalid),
                    column,
                    column_name,
                    path,
                    "literal",
                    values.filter(invalid),
                )

    # After the nested values are checked, so Custom never sees nulls or values of the wrong
    # kind that the annotation rejects
    if not passed_below or errors.path_failed(column_name, path):
        return False
    for validator in field.validators:
        with errors.check():
            violation = _find_nested_violation(node, values, validator, column_name, path)
            if violation is None:
                continue
            _raise_violation(
                violation, check_name(validator), values, rows(), column, column_name, path
            )
    return True


def _literal_values_of_dtype(allowed: tuple[Any, ...], dtype: pl.DataType) -> list[Any]:
    """
    The values of a Literal a column in ``dtype`` may hold, so that is_in gets values of one
    type and does not fall back to comparing the Python values one by one.
    """
    if len(literal_types(allowed)) <= 1:
        return [v for v in allowed if v is not None]

    def fits(value: Any) -> bool:
        t = type(value)
        if t not in TYPE_CHECKERS:
            # No dtype tells whether it holds such values (bytes, Enum members)
            return True
        return (
            TYPE_CHECKERS[t].dtype(dtype)
            # 0 == 0.0, so a Float64 column passes Literal[0, 1.5] as at the top level
            or (t in (int, float) and dtype.is_numeric())
            # is_in reads a date as midnight on a Datetime column
            or (t is date and dtype == pl.Datetime)
        )

    return [v for v in allowed if v is not None and fits(v)]


def _find_nested_violation(
    node: Scalar | ListOf | StructOf,
    values: pl.Series,
    validator: Any,
    column_name: str,
    path: str,
) -> Violation | None:
    """Find the values at ``path`` a validator rejects; list validators look at lengths."""
    if isinstance(node, ListOf) and isinstance(validator, MinLen):
        mask = values.list.len() < validator.min_length
        violation = Violation(mask, "contains lists shorter than minimum length", with_length)
    elif isinstance(node, ListOf) and isinstance(validator, MaxLen):
        mask = values.list.len() > validator.max_length
        violation = Violation(mask, "contains lists longer than maximum length", with_length)
    elif isinstance(node, (ListOf, StructOf)):
        # Custom is the only other validator a list or struct allows; it gets Python values
        mask = pl.Series(
            [not validator.func(value) for value in values.to_list()], dtype=pl.Boolean
        )
        violation = Violation(mask, validator.message)
    else:
        try:
            return find_violation(values, validator, column_name)
        except ValidationError as e:
            raise e._with_path(nested_path(column_name, path)) from e
    return violation if violation.mask.any() else None


def _raise_violation(
    violation: Violation,
    check: str,
    values: pl.Series,
    rows: pl.Series,
    column: pl.Series,
    column_name: str,
    path: str,
) -> NoReturn:
    mask = violation.mask
    invalid_values = values.filter(mask)
    invalid_rows = rows.filter(mask)
    sample_rows = invalid_rows.head(MAX_SAMPLE_SIZE)
    samples = list(
        zip(
            sample_rows.to_list(),
            invalid_values.head(MAX_SAMPLE_SIZE).to_list(),
            column.gather(sample_rows).to_list(),
        )
    )
    raise nested_violation_error(
        violation.message,
        samples,
        invalid_values.len(),
        violation.format_value,
        column_name,
        path,
        check,
        lambda: list(zip(invalid_rows.to_list(), invalid_values.to_list())),
    )


def nested_dtype(field: Field, column: str | None = None) -> pl.DataType:
    """
    Build the polars dtype of an empty List or Struct column.

    Raises:
        ValidationError: naming ``column`` and where in it, for a dtype class that needs
            arguments
    """
    return _nested_dtype(field, column, column or "")


def _nested_dtype(field: Field, column: str | None, path: str) -> pl.DataType:
    node = field.node
    if isinstance(node, ListOf):
        return pl.List(_nested_dtype(node.element, column, f"{path}[]"))
    if isinstance(node, StructOf):
        return pl.Struct(
            {
                name: _nested_dtype(sub, column, f"{path}.{name}")
                for name, sub in node.fields.items()
            }
        )
    return dtype_for_type(node.type, column, column and nested_path(column, path))
