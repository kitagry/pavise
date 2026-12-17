"""Validation of List and Struct columns for pandas, which supports them only as pd.ArrowDtype."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any, Literal, NoReturn, get_args, get_origin

import numpy as np
import numpy.typing as npt
import pandas as pd

from pavise._annotations import (
    Field,
    ListOf,
    Scalar,
    StructOf,
    format_field,
    literal_base_type,
    literal_types,
    nested_error,
    nested_path,
    nested_violation_error,
    scalar_types,
)
from pavise._errors import ErrorCollector
from pavise._pandas.validator_impl import (
    MAX_SAMPLE_SIZE,
    _to_python_scalar,
    _to_python_scalars,
    find_violation,
)
from pavise._violation import Violation, check_name, with_length
from pavise.exceptions import Failures, ValidationError
from pavise.validators import MaxLen, MinLen

# pyarrow.types predicates accepted for each scalar type inside a List or Struct column. Names,
# not functions, so pyarrow is imported only when such a column is checked; a predicate missing
# from an older pyarrow simply never matches.
_ARROW_PREDICATES: dict[Any, tuple[str, ...]] = {
    int: ("is_integer",),
    float: ("is_floating",),
    str: ("is_string", "is_large_string", "is_string_view"),
    bool: ("is_boolean",),
    datetime: ("is_timestamp",),
    # Matches top-level date columns, which accept timestamps as well
    date: ("is_date", "is_timestamp"),
    timedelta: ("is_duration",),
}

_LIST_PREDICATES = (
    "is_list",
    "is_large_list",
    "is_fixed_size_list",
    "is_list_view",
    "is_large_list_view",
)

_ARROW_DTYPE_HINT = (
    "\n  (pavise checks list and struct columns only with pd.ArrowDtype, "
    "e.g. dtype=pd.ArrowDtype(pa.list_(pa.string())))"
)


def _matches(arrow_type: Any, predicate_names: tuple[str, ...]) -> bool:
    import pyarrow as pa

    return any(getattr(pa.types, name, lambda _: False)(arrow_type) for name in predicate_names)


def check_nested_column(
    field: Field, series: pd.Series, column_name: str, strict: bool, errors: ErrorCollector
) -> None:
    """
    Check a List or Struct column's dtype level by level, then its values.

    When ``errors`` does not fail fast, each path is checked on its own, as columns are: a
    path of the wrong type skips the values below it.
    """
    arrow_type = getattr(series.dtype, "pyarrow_dtype", None)
    if arrow_type is None:
        raise ValidationError(
            f"expected {format_field(field)}, got {series.dtype}{_ARROW_DTYPE_HINT}",
            column_name=column_name,
            check="dtype",
        )

    import pyarrow as pa

    if pa.types.is_null(arrow_type) and not field.nullable:
        # As for a scalar column: a column of the null type, even without rows, has no dtype
        # to hold the declared type, so only an optional one takes it (#239)
        error = nested_error(
            f"expected {format_field(field)}, got {series.dtype}", column_name, column_name, "dtype"
        )
        return errors.reject(error, column_name, column_name)
    _check_type(field, arrow_type, str(series.dtype), column_name, column_name, strict, errors)
    if errors.path_failed(column_name, column_name):
        return

    values = pa.array(series)
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    _check_values(
        field,
        values,
        lambda: np.arange(len(series)),
        series,
        values,
        column_name,
        column_name,
        errors,
    )


def _check_type(
    field: Field,
    arrow_type: Any,
    shown: str,
    column_name: str,
    path: str,
    strict: bool,
    errors: ErrorCollector,
) -> None:
    """Compare ``arrow_type`` with ``field``; ``shown`` is how the type reads in errors."""
    import pyarrow as pa

    # Arrow infers null from nulls and empty lists alone; whether nulls are allowed is
    # checked on the values
    if pa.types.is_null(arrow_type):
        return

    node = field.node
    if isinstance(node, ListOf):
        if not _matches(arrow_type, _LIST_PREDICATES):
            error = nested_error(
                f"expected {format_field(field)}, got {shown}", column_name, path, "dtype"
            )
            return errors.reject(error, column_name, path)
        element_type = arrow_type.value_type
        element_path = f"{path}[]"
        _check_type(
            node.element, element_type, str(element_type), column_name, element_path, strict, errors
        )
    elif isinstance(node, StructOf):
        if not pa.types.is_struct(arrow_type):
            error = nested_error(
                f"expected {format_field(field)}, got {shown}", column_name, path, "dtype"
            )
            return errors.reject(error, column_name, path)
        actual = {
            arrow_type.field(i).name: arrow_type.field(i).type for i in range(arrow_type.num_fields)
        }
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
            sub_type = actual[name]
            _check_type(sub, sub_type, str(sub_type), column_name, f"{path}.{name}", strict, errors)
        extra = sorted(set(actual) - set(node.fields))
        if strict and extra:
            error = nested_error(
                f"Strict mode: unexpected struct fields {extra}", column_name, path, "strict"
            )
            errors.reject(error, column_name)
    else:
        with errors.check(column_name, path):
            _check_scalar_type(node, arrow_type, shown, column_name, path)


def _check_scalar_type(
    node: Scalar, arrow_type: Any, shown: str, column_name: str, path: str
) -> None:
    expected = scalar_types(node.type)
    if Any in expected:
        return
    # A Literal of values of several types takes the type of any of them, as a union does
    if any(_matches_type(arrow_type, t) for t in expected):
        return
    names = " | ".join(map(_type_name, expected))
    if all(t not in _ARROW_PREDICATES for t in expected):
        raise nested_error(f"unsupported type: {names}", column_name, path)
    raise nested_error(f"expected {names}, got {shown}", column_name, path, "dtype")


def _type_name(t: Any) -> str:
    return getattr(t, "__name__", str(t))


def _matches_type(arrow_type: Any, t: Any) -> bool:
    return t in _ARROW_PREDICATES and _matches(arrow_type, _ARROW_PREDICATES[t])


def _literal_values_of_type(allowed: tuple[Any, ...], arrow_type: Any) -> list[Any]:
    """
    The values of a Literal an ``arrow_type`` array may hold, all of one Python type, as Arrow
    builds an array of one type.
    """
    if len(literal_types(allowed)) <= 1:
        return [v for v in allowed if v is not None]
    is_float = _matches_type(arrow_type, float)
    numeric = is_float or _matches_type(arrow_type, int)
    found: list[Any] = []
    for value in allowed:
        if value is None:
            continue
        if _matches_type(arrow_type, type(value)):
            found.append(value)
        elif numeric and type(value) in (int, float):
            # 0 == 0.0, so a float column passes Literal[0, 1.5] as at the top level
            if is_float:
                found.append(float(value))
            elif float(value).is_integer():
                found.append(int(value))
    return found


def _raise_for_positions(
    message: str,
    positions: npt.NDArray[np.intp],
    series: pd.Series,
    column: Any,
    column_name: str,
    path: str,
    check: str,
    invalid: Any = None,
) -> NoReturn:
    """
    Raise for the values found at row ``positions``, showing the whole rows as samples.

    ``invalid`` holds the Arrow values that failed, one per position, for the failure
    cases; they are null values if not given.
    """
    invalid_positions: list[int] = np.unique(positions).tolist()
    samples: list[tuple[Any, ...]] = [
        (_to_python_scalar(series.index[pos]), column[pos].as_py())
        for pos in invalid_positions[:MAX_SAMPLE_SIZE]
    ]

    raise ValidationError.new_with_samples(
        column_name,
        message,
        samples,
        len(invalid_positions),
        path=nested_path(column_name, path),
        check=check,
        failures=_row_values(series, positions, invalid),
    )


def _row_values(series: pd.Series, positions: npt.NDArray[np.intp], values: Any) -> Failures:
    """The row label of each position with the Arrow value found there, or None if no values."""

    # Taken now, so the error keeps only the failing labels rather than the whole column
    labels = series.index[positions]

    def failures() -> list[tuple[Any, Any]]:
        found = [None] * len(positions) if values is None else values.to_pylist()
        return list(zip(_to_python_scalars(labels.tolist()), found))

    return failures


def _check_values(
    field: Field,
    values: Any,
    positions: Callable[[], npt.NDArray[np.intp]],
    series: pd.Series,
    column: Any,
    column_name: str,
    path: str,
    errors: ErrorCollector,
) -> bool:
    """
    Check nulls, Literal values and validators of ``values``, the Arrow values at ``path``.

    ``positions`` returns the row position each value comes from, so errors can show the whole
    row (``column`` is the column as an Arrow array, ``series`` gives the row labels). It is
    called only to raise, since building the positions costs as much as checking the values.

    Returns whether the type, nulls and Literal values at ``path`` and below all passed.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    if errors.path_failed(column_name, path):
        return False
    if values.null_count:
        is_null = values.is_null().to_numpy(zero_copy_only=False)
        if not field.nullable:
            # As in a column, nulls leave out the validators here, but not the values below
            with errors.check(column_name, path):
                _raise_for_positions(
                    "is non-optional but contains null values",
                    positions()[is_null],
                    series,
                    column,
                    column_name,
                    path,
                    "nullable",
                )
        keep = ~is_null
        values = values.filter(pa.array(keep))
        positions = _select_positions(positions, keep)
    if pa.types.is_null(values.type):
        return not errors.path_failed(column_name, path)

    node = field.node
    passed_below = True
    if isinstance(node, ListOf):
        passed_below = _check_values(
            node.element,
            pc.call_function("list_flatten", [values]),
            _list_element_positions(positions, values),
            series,
            column,
            column_name,
            f"{path}[]",
            errors,
        )
    elif isinstance(node, StructOf):
        present = {values.type.field(i).name for i in range(values.type.num_fields)}
        for name, sub in node.fields.items():
            if name in present:
                passed = _check_values(
                    sub,
                    pc.call_function(
                        "struct_field",
                        [values],
                        pc.StructFieldOptions([values.type.get_field_index(name)]),
                    ),
                    positions,
                    series,
                    column,
                    column_name,
                    f"{path}.{name}",
                    errors,
                )
            else:
                passed = not errors.path_failed(column_name, f"{path}.{name}")
            passed_below = passed_below and passed
    elif get_origin(node.type) is Literal and not errors.path_failed(column_name, path):
        allowed = get_args(node.type)
        non_null = _literal_values_of_type(allowed, values.type)
        value_set = pa.array(non_null) if non_null else pa.array([], type=values.type)
        in_set = pc.call_function("is_in", [values], pc.SetLookupOptions(value_set))
        invalid = ~in_set.to_numpy(zero_copy_only=False)
        if invalid.any():
            with errors.check(column_name, path):
                _raise_for_positions(
                    f"expected one of {allowed}, got invalid values",
                    positions()[invalid],
                    series,
                    column,
                    column_name,
                    path,
                    "literal",
                    values.filter(pa.array(invalid)),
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
                violation,
                check_name(validator),
                values,
                positions,
                series,
                column,
                column_name,
                path,
            )
    return True


def _select_positions(
    positions: Callable[[], npt.NDArray[np.intp]], keep: npt.NDArray[np.bool_]
) -> Callable[[], npt.NDArray[np.intp]]:
    # A function rather than an inline lambda: ``positions = lambda: positions()[keep]`` would
    # look up the reassigned name when called and recurse forever
    return lambda: positions()[keep]


def _list_element_positions(
    positions: Callable[[], npt.NDArray[np.intp]], lists: Any
) -> Callable[[], npt.NDArray[np.intp]]:
    """Positions of the elements of ``lists``, each taken from the list it belongs to."""
    import pyarrow.compute as pc

    def element_positions() -> npt.NDArray[np.intp]:
        parents = pc.call_function("list_parent_indices", [lists])
        return positions()[parents.to_numpy(zero_copy_only=False)]

    return element_positions


def _find_nested_violation(
    node: Scalar | ListOf | StructOf,
    values: Any,
    validator: Any,
    column_name: str,
    path: str,
) -> Violation | None:
    """Find the values at ``path`` a validator rejects; list validators look at lengths."""
    import pyarrow.compute as pc

    if isinstance(node, ListOf) and isinstance(validator, (MinLen, MaxLen)):
        lengths = pc.call_function("list_value_length", [values]).to_numpy(zero_copy_only=False)
        if isinstance(validator, MinLen):
            mask = lengths < validator.min_length
            violation = Violation(mask, "contains lists shorter than minimum length", with_length)
        else:
            mask = lengths > validator.max_length
            violation = Violation(mask, "contains lists longer than maximum length", with_length)
    elif isinstance(node, (ListOf, StructOf)):
        # Custom is the only other validator a list or struct allows; it gets Python values
        mask = np.array([not validator.func(value) for value in values.to_pylist()], dtype=bool)
        violation = Violation(mask, validator.message)
    else:
        leaf = values.to_pandas(types_mapper=pd.ArrowDtype)
        try:
            # A nested date also accepts timestamps, which may hold times
            found = find_violation(leaf, validator, column_name, schema_type=node.type)
        except ValidationError as e:
            raise e._with_path(nested_path(column_name, path)) from e
        if found is None:
            return None
        violation = Violation(found.mask.to_numpy(), found.message, found.format_value)
    return violation if violation.mask.any() else None


def _raise_violation(
    violation: Violation,
    check: str,
    values: Any,
    positions: Callable[[], npt.NDArray[np.intp]],
    series: pd.Series,
    column: Any,
    column_name: str,
    path: str,
) -> NoReturn:
    import pyarrow as pa

    mask = violation.mask
    invalid_values = values.filter(pa.array(mask))
    invalid_positions = positions()[mask]
    samples = [
        (_to_python_scalar(series.index[pos]), value, column[int(pos)].as_py())
        for pos, value in zip(
            invalid_positions[:MAX_SAMPLE_SIZE],
            invalid_values[:MAX_SAMPLE_SIZE].to_pylist(),
        )
    ]
    raise nested_violation_error(
        violation.message,
        samples,
        len(invalid_positions),
        violation.format_value,
        column_name,
        path,
        check,
        _row_values(series, invalid_positions, invalid_values),
    )


def nested_dtype(field: Field) -> pd.ArrowDtype:
    """Build the pd.ArrowDtype of an empty List or Struct column."""
    return pd.ArrowDtype(_arrow_type(field))


def _arrow_type(field: Field) -> Any:
    import pyarrow as pa

    node = field.node
    if isinstance(node, ListOf):
        return pa.list_(_arrow_type(node.element))
    if isinstance(node, StructOf):
        return pa.struct([(name, _arrow_type(sub)) for name, sub in node.fields.items()])

    return {
        int: pa.int64(),
        float: pa.float64(),
        bool: pa.bool_(),
        datetime: pa.timestamp("ns"),
        date: pa.date32(),
        timedelta: pa.duration("ns"),
    }.get(literal_base_type(node.type), pa.string())
