"""Pandas-specific validator implementations."""

import functools
import math
import numbers
import operator
import re
from collections.abc import Callable, Iterable
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any, Literal

import numpy as np
import pandas as pd

from pavise._bounds import (
    is_numpy_temporal,
    numpy_temporal_attoseconds,
    numpy_temporal_in_unit,
    temporal_kind,
)
from pavise._errors import ErrorCollector
from pavise._regex import fullmatch_pattern, invalid_pattern_error
from pavise._violation import Violation, check_name, with_length
from pavise.exceptions import Failures, ValidationError
from pavise.validators import Custom, Ge, Gt, In, Le, Lt, MaxLen, MinLen, Range, Regex, Unique

# The units of a datetime column, on numpy and on pyarrow storage
TimeUnit = Literal["s", "ms", "us", "ns"]

# Maximum number of invalid sample values to show in error messages
MAX_SAMPLE_SIZE = 5

# Maps each comparison validator to the operator that detects violations and its symbol
_COMPARISONS = {
    Ge: (operator.lt, ">="),
    Gt: (operator.le, ">"),
    Le: (operator.gt, "<="),
    Lt: (operator.ge, "<"),
}

_BOUND_VALIDATORS = (Range, *_COMPARISONS)

# numpy time units finer than nanoseconds, the finest unit a pandas column stores
_SUB_NANOSECOND_UNITS = frozenset({"ps", "fs", "as"})

# infer_dtype kinds of object columns whose values can be ordered against a bound
_ORDERABLE_OBJECT_KINDS = frozenset(
    {
        "integer",
        "floating",
        "mixed-integer-float",
        "decimal",
        "date",
        "datetime",
        "datetime64",
        "timedelta",
        "timedelta64",
        "time",
    }
)


def apply_validators(
    series: pd.Series,
    validators: Iterable[Any],
    col_name: str,
    schema_type: Any,
    errors: ErrorCollector,
    label: str | None = None,
) -> None:
    """
    Apply validators to a pandas Series in order, raising for the first one that fails
    when ``errors`` fails fast.

    Args:
        series: pandas Series to validate
        validators: Validator instances (e.g., Range, Unique, In, Regex, MinLen, MaxLen)
        col_name: column name for error messages
        schema_type: the column's type in the schema (a tuple of types for a union), which
            the dtype alone does not tell: a ``date`` column may be stored as datetime64
        errors: where to keep the error of each validator that fails, to go on with the
            next one, when not failing fast
        label: how errors name where the values are, if not as a column (the index or a
            level of a MultiIndex)

    Raises:
        ValidationError: if validation fails
    """
    # str.len() loops in Python over object columns, so MinLen and MaxLen share one result.
    str_len = functools.cache(lambda: series.str.len())
    for validator in validators:
        with errors.check():
            violation = find_violation(series, validator, col_name, str_len, schema_type)
            if violation is None:
                continue
            samples, total_invalid = get_invalid_samples(series, violation.mask)
            raise ValidationError.new_with_samples(
                col_name,
                violation.message,
                samples,
                total_invalid,
                violation.format_value,
                check=check_name(validator),
                failures=invalid_values(series, violation.mask),
                label=label,
            )


def find_violation(
    series: pd.Series,
    validator: Any,
    col_name: str,
    str_len: Callable[[], pd.Series] | None = None,
    schema_type: Any = None,
) -> Violation | None:
    """
    Find the values a validator rejects, or None if it accepts them all.

    ``str_len`` returns ``series.str.len()``, so validators can share it. ``schema_type`` is
    the column's type in the schema, as for ``apply_validators``.

    Raises:
        ValidationError: if the validator cannot be applied to the series at all
    """
    try:
        return _find_violation(series, validator, col_name, str_len, schema_type)
    except ValidationError as e:
        # Such as a bound on a column of strings: the validator fails as a whole
        e.check = check_name(validator)
        raise


def _find_violation(
    series: pd.Series,
    validator: Any,
    col_name: str,
    str_len: Callable[[], pd.Series] | None,
    schema_type: Any,
) -> Violation | None:
    if isinstance(validator, _BOUND_VALIDATORS):
        _require_orderable(series, validator, col_name, schema_type)

    if isinstance(validator, Range):
        violation = _find_range(series, validator, col_name)
    elif isinstance(validator, (Ge, Gt, Le, Lt)):
        violation = _find_comparison(series, validator, col_name)
    elif isinstance(validator, Unique):
        # keep=False also marks first occurrences for the error, which is slower than the
        # default, so pay for it only once a duplicate is known to exist.
        if not series.duplicated().any():
            return None
        violation = Violation(series.duplicated(keep=False), "contains duplicate values")
    elif isinstance(validator, In):
        # isin is False rather than NA for nulls, so leave them to the optional check as
        # the comparison validators do
        allowed = validator.allowed_values
        if _holds_dates(schema_type):
            allowed = _date_schema_in_values(allowed)
        violation = Violation(
            ~series.isin(_in_values_for(series, allowed)) & series.notna(),
            "contains values not in allowed values",
        )
    elif isinstance(validator, Regex):
        violation = _find_regex(series, validator, col_name)
    elif isinstance(validator, MinLen):
        violation = Violation(
            _str_len(series, str_len) < validator.min_length,
            "contains strings shorter than minimum length",
            with_length,
        )
    elif isinstance(validator, MaxLen):
        violation = Violation(
            _str_len(series, str_len) > validator.max_length,
            "contains strings longer than maximum length",
            with_length,
        )
    elif isinstance(validator, Custom):
        violation = Violation(_custom_rejects(series, validator.func), validator.message)
    else:
        raise ValidationError(f"Unknown validator type: {type(validator)}")

    # Nullable dtypes (Int64, string) yield NA where the comparison is undefined; NA is not
    # a violation here, since nulls are handled by the optional check.
    mask = violation.mask.fillna(False).astype(bool)
    if not mask.any():
        return None
    return Violation(mask, violation.message, violation.format_value)


def _in_values_for(series: pd.Series, values: Iterable[Any]) -> Iterable[Any]:
    """
    The allowed values of In that can match a value of the series, as pavise reads them.

    On a datetime column a date means midnight of that day, as a date bound does, and only
    dates and datetimes can match; a naive one matches no value of a tz-aware column. isin
    decides this differently across pandas versions and storages: pandas 2 casts other values
    such as strings (with a FutureWarning), pandas 3 never matches a date, and pyarrow casts
    strings, integers on a timestamp column and datetimes on a date column, and refuses a naive
    value or a string on a tz-aware column. isin also rounds a value finer than the column's
    unit to that unit.
    """
    if isinstance(series.dtype, pd.ArrowDtype):
        if is_arrow_type(series, "is_date"):
            return _date_in_values(values)
        if is_arrow_type(series, "is_timestamp"):
            arrow_type = series.dtype.pyarrow_dtype
            return _timestamp_in_values(values, arrow_type.unit, arrow_type.tz is not None)
        if is_arrow_type(series, "is_duration"):
            return _duration_in_values(values, series.dtype.pyarrow_dtype.unit)
        return values
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return _timestamp_in_values(values, series.dt.unit, series.dt.tz is not None)
    if pd.api.types.is_timedelta64_dtype(series.dtype):
        return _duration_in_values(values, series.dt.unit)
    if series.dtype == object:
        # An object column compares with ==, where no datetime equals a date, and may hold
        # dates, datetimes or both. Read a naive midnight datetime as its date and a date as
        # its midnight, as on datetime64 and pyarrow date columns
        values = list(values)
        datetimes = [v for v in values if isinstance(v, (datetime, np.datetime64))]
        midnights = [
            datetime.combine(v, time())
            for v in values
            if isinstance(v, date) and not isinstance(v, datetime)
        ]
        return values + _date_in_values(datetimes) + midnights
    return values


def _holds_dates(schema_type: Any) -> bool:
    """
    Whether the schema types a column's datetimes as dates: ``date`` or a union with it.

    A union that also has ``datetime`` or ``Any`` holds datetimes as themselves.
    """
    if isinstance(schema_type, tuple):
        return date in schema_type and datetime not in schema_type and Any not in schema_type
    return schema_type is date


def _date_schema_in_values(values: Iterable[Any]) -> list[Any]:
    """
    The allowed values of In for a column the schema types as ``date``.

    pandas also stores a date column as datetime64, pyarrow timestamps or datetime objects,
    which may hold times, so the dtype alone cannot tell it from a datetime column. Only dates
    and naive midnights can match a date, whatever is stored
    (https://github.com/kitagry/pavise/issues/167); values of the union's other types are kept.
    """
    values = list(values)
    temporal = [v for v in values if isinstance(v, (date, np.datetime64))]
    others = [v for v in values if not isinstance(v, (date, np.datetime64))]
    return others + _date_in_values(temporal)


def _timestamp_in_values(values: Iterable[Any], unit: TimeUnit, aware: bool) -> list[pd.Timestamp]:
    """The allowed values that can equal a value of a datetime column of the unit."""
    timestamps = []
    for value in values:
        if not isinstance(value, (date, np.datetime64)):
            continue
        try:
            timestamp = pd.Timestamp(value)
            if timestamp is pd.NaT or (timestamp.tzinfo is not None) != aware:
                continue
            # round_ok=False refuses a value finer than the unit, which equals none of the
            # column's values, and the column's unit cannot hold one out of its range
            timestamps.append(timestamp.as_unit(unit, round_ok=False))
        except (ValueError, OverflowError):
            continue
    return timestamps


def _duration_in_values(values: Iterable[Any], unit: str) -> list[Any]:
    """
    The allowed values for a timedelta column, with durations as np.timedelta64 in its unit.

    As on polars, a np.timedelta64 equals a duration of the same length whatever its unit, and
    NaT, durations in months or years and durations finer than the column's unit equal nothing.
    isin would round a duration finer than the column's unit to that unit and refuses some
    numpy units, and pyarrow refuses np.timedelta64 in days, weeks or units finer than
    nanoseconds: https://github.com/kitagry/pavise/issues/186
    """
    per_unit = numpy_temporal_attoseconds(np.timedelta64(1, unit))
    in_unit = []
    for value in values:
        # pandas Timedeltas carry nanoseconds that timedelta arithmetic drops
        if hasattr(value, "to_timedelta64"):
            value = value.to_timedelta64()
        elif isinstance(value, timedelta):
            value = np.timedelta64(value // timedelta(microseconds=1), "us")
        if not isinstance(value, np.timedelta64):
            in_unit.append(value)
            continue
        if np.isnat(value):
            continue
        try:
            attoseconds = numpy_temporal_attoseconds(value)
        except TypeError:  # months and years
            continue
        count, finer = divmod(attoseconds, per_unit)
        # The lowest int64 is NaT
        if not finer and -(2**63) < count < 2**63:
            in_unit.append(np.timedelta64(count, unit))
    return in_unit


def _date_in_values(values: Iterable[Any]) -> list[date]:
    """
    The allowed values that can equal a value of a date column, as dates.

    A naive datetime at midnight is the date of that day, as on a datetime64 column storing
    dates, and other datetimes match no date (https://github.com/kitagry/pavise/issues/147).
    pyarrow would cast a datetime to its date, dropping the time.
    """
    dates = []
    for value in values:
        if isinstance(value, (datetime, np.datetime64)):
            try:
                timestamp = pd.Timestamp(value)
            except (ValueError, OverflowError):
                continue
            if not isinstance(timestamp, pd.Timestamp) or timestamp.tzinfo is not None:
                continue  # NaT, or an aware datetime, which names an instant rather than a day
            if timestamp != timestamp.normalize():
                continue
            try:
                dates.append(timestamp.date())
            except NotImplementedError:
                continue  # a datetime64 beyond the years a Python date can hold
        elif isinstance(value, date):
            dates.append(value)
    return dates


def _str_len(series: pd.Series, str_len: Callable[[], pd.Series] | None) -> pd.Series:
    return series.str.len() if str_len is None else str_len()


def _custom_rejects(series: "pd.Series", func: Callable[[Any], bool]) -> "pd.Series":
    """Where func rejects a value; nulls are left to the optional check, as on polars."""
    present = series.notna().to_numpy()
    rejects = np.zeros(len(series), dtype=bool)
    if present.any():
        # Applied to the non-null values only, a masked Int64 array is not cast to float64 on
        # pandas 2, so func gets the column's own Python values on every pandas version
        accepted = series.iloc[present].apply(func)
        rejects[present] = [not ok for ok in accepted]
    return pd.Series(rejects, index=series.index)


def get_invalid_samples(
    series: pd.Series, invalid_mask: pd.Series
) -> tuple[list[tuple[Any, Any]], int]:
    """
    Extract invalid samples and total count from an invalid mask.

    Args:
        series: pandas Series being validated
        invalid_mask: Boolean mask indicating invalid values

    Returns:
        Tuple of (samples, total_invalid) where samples is a list of (index, value) tuples
    """
    # Nullable dtypes (Int64, string) yield NA where the comparison is undefined; NA is not
    # a violation here, since nulls are handled by the optional check.
    positions = np.flatnonzero(invalid_mask.to_numpy(dtype=bool, na_value=False))
    # Select by position: a label lookup returns every row sharing a duplicated index label
    invalid = series.iloc[positions[:MAX_SAMPLE_SIZE]]
    samples = [
        (_to_python_scalar(invalid.index[pos]), _to_python_scalar(invalid.iloc[pos]))
        for pos in range(len(invalid))
    ]
    return samples, len(positions)


def invalid_values(series: pd.Series, invalid_mask: pd.Series) -> Failures:
    """Every value ``invalid_mask`` marks, with its row label, as Python values when called."""
    positions = np.flatnonzero(invalid_mask.to_numpy(dtype=bool, na_value=False))
    # Taken now, so changes to the DataFrame after the error do not show in it (pandas < 3
    # shares the data without copy-on-write), and only the failing values are kept
    invalid = series.iloc[positions].copy()
    return lambda: list(
        zip(_to_python_scalars(invalid.index.tolist()), _to_python_scalars(invalid.to_list()))
    )


def _to_python_scalars(values: list[Any]) -> list[Any]:
    """
    ``_to_python_scalar`` of each value, which tolist() has already done for most dtypes: only
    a list holding a value it changes is changed one value at a time (#299).
    """
    types = set(map(type, values))
    if tuple in types:
        # A MultiIndex gives its labels as tuples that mostly hold Python scalars already, so
        # what is in them decides, not that they are tuples
        types.discard(tuple)
        types.update(type(v) for value in values if type(value) is tuple for v in value)
    if any(issubclass(t, (np.generic, tuple)) for t in types):
        return [_to_python_scalar(value) for value in values]
    return values


def _to_python_scalar(value: Any) -> Any:
    """Unwrap numpy scalars so repr shows `2`, not numpy >= 2's `np.int64(2)`."""
    # .item() on datetime64/timedelta64 can return a bare int (ns unit), losing the meaning
    if isinstance(value, np.generic) and not isinstance(value, (np.datetime64, np.timedelta64)):
        return value.item()
    # The label of a row in a MultiIndex
    if type(value) is tuple:
        return tuple(_to_python_scalar(v) for v in value)
    return value


def _require_orderable(series: pd.Series, validator: Any, col_name: str, schema_type: Any) -> None:
    """Reject columns that cannot be meaningfully ordered against a bound."""
    # bool counts as numeric in pandas but not in polars; exclude it so both backends agree
    if pd.api.types.is_bool_dtype(series):
        orderable = False
    elif (
        pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
        or pd.api.types.is_timedelta64_dtype(series)
    ):
        orderable = True
    elif _is_arrow_temporal(series):
        orderable = True
    elif series.dtype == object:
        # Any-typed or Decimal columns land in object dtype; polars accepts the equivalent dtypes
        kind = pd.api.types.infer_dtype(series, skipna=True)
        # An empty or all-null date column, as make_empty() gives it, has no value to infer from
        orderable = kind in _ORDERABLE_OBJECT_KINDS or (
            kind == "empty" and _holds_dates(schema_type)
        )
    else:
        orderable = False
    if not orderable:
        raise ValidationError(
            f"{type(validator).__name__} requires a numeric or temporal column, got {series.dtype}",
            column_name=col_name,
        )


def is_arrow_type(series: pd.Series, predicate_name: str) -> bool:
    """Whether the series is a pd.ArrowDtype column matching the named pyarrow.types predicate."""
    # pyarrow_dtype only exists on pd.ArrowDtype (pandas 1.5+), and pyarrow is installed whenever
    # that dtype is in use, so neither has to be imported up front
    arrow_type = getattr(series.dtype, "pyarrow_dtype", None)
    if arrow_type is None:
        return False
    import pyarrow as pa

    return getattr(pa.types, predicate_name)(arrow_type)


def _is_arrow_temporal(series: pd.Series) -> bool:
    """Whether the series is a pd.ArrowDtype column of a date, time, timestamp or duration type."""
    return is_arrow_type(series, "is_temporal")


def _compare(
    series: pd.Series, op: Callable[[Any, Any], Any], bound: Any, validator: Any, col_name: str
) -> pd.Series:
    """Compare series with a bound, reporting an incomparable bound as a ValidationError."""
    if _outside_integer_dtype(series, bound):
        # Every value lies on the same side of such a bound as 0 does, so skip comparing
        return series.notna() & bool(op(0, bound))
    try:
        if temporal_kind(bound) is not None and pd.api.types.is_numeric_dtype(series.dtype):
            # numpy compares an integer column with a timedelta64 as its count, and refuses
            # a float column; neither a duration nor an instant bounds numbers:
            # https://github.com/kitagry/pavise/issues/176
            raise TypeError(f"{bound!r} cannot bound numbers")
        compared = bound
        if is_numpy_temporal(bound):
            # pandas raises ValueError for a duration in months; polars refuses it, so refuse
            # it, and bounds without a unit, here too
            numpy_temporal_attoseconds(bound)
            if np.datetime_data(bound.dtype)[0] in _SUB_NANOSECOND_UNITS:
                # pandas reads an instant finer than nanoseconds as a count of nanoseconds and
                # refuses such a duration; no pandas column is finer than nanoseconds, so the
                # bound rounded to them for op compares exactly
                compared = np.array(numpy_temporal_in_unit(bound, "ns", op)).astype(
                    f"{bound.dtype.kind}8[ns]"
                )[()]
        if isinstance(bound, (datetime, np.datetime64)) and _holds_date_objects(series):
            return _compare_as_midnights(series, op, bound)
        if (
            isinstance(bound, date)
            and not isinstance(bound, datetime)
            and pd.api.types.is_datetime64_any_dtype(series)
            # pandas 3 reports pyarrow date columns as datetime64-like, but they compare with a
            # plain date and refuse a Timestamp
            and not is_arrow_type(series, "is_date")
        ):
            # date columns are stored as datetime64, which refuses to compare with a plain date.
            # Converting inside the try: pandas 1.x cannot represent dates outside the
            # nanosecond range and raises OutOfBoundsDatetime
            return op(series, pd.Timestamp(bound))
        compared = _bound_in_float_precision(series, compared)
        try:
            return op(series, compared)
        except OverflowError:
            # pyarrow converts an integer bound to int64 even for uint64 columns, whose values
            # can lie beyond it; Python compares the values with it exactly
            return op(series.astype(object), compared)
    except (TypeError, pd.errors.OutOfBoundsDatetime) as e:
        raise ValidationError(
            f"{type(validator).__name__} bound {bound!r} cannot be compared with "
            f"{series.dtype} values",
            column_name=col_name,
        ) from e


def _holds_date_objects(series: pd.Series) -> bool:
    """Whether the series is an object column of datetime.date values and nulls."""
    if series.dtype != object:
        return False
    # infer_dtype counts datetimes among dates, which would lose their time of day below
    return all(type(value) is date for value in series.dropna())


def _compare_as_midnights(
    series: pd.Series, op: Callable[[Any, Any], Any], bound: Any
) -> pd.Series:
    """
    Compare date objects with an instant as their midnights, as a datetime64 column does.

    Python refuses to compare a date with a datetime. numpy would convert the days to the
    instant's unit, which overflows silently for dates beyond 1678-2262 in nanoseconds, so the
    instant is counted in days instead, rounded so that the comparison stays exact.
    """
    if isinstance(bound, datetime):
        if bound.tzinfo is not None:
            # As a timezone-naive datetime64 column refuses it, since that would assume a time
            # zone
            raise TypeError(f"{bound!r} has a time zone")
        # numpy reads a Timestamp as a datetime, dropping its nanoseconds
        bound = bound.to_datetime64() if isinstance(bound, pd.Timestamp) else np.datetime64(bound)
    days = np.array(series.where(series.notna(), None).tolist(), dtype="datetime64[D]")
    compared = np.datetime64(numpy_temporal_in_unit(bound, "D", op), "D")
    return pd.Series(op(days, compared), index=series.index) & series.notna()


def _bound_in_float_precision(series: pd.Series, bound: Any) -> Any:
    """
    A real bound rounded to the precision of a float column, or the bound as it is.

    polars compares a float column with its bounds rounded to the column's precision. pandas
    leaves the precision to numpy, pyarrow or Python: a single-precision column is compared
    in double precision with a pyarrow column, on numpy < 2 with an integer or a float beyond
    3.4e38, and exactly with a Decimal or a Fraction, as is a double-precision column
    (https://github.com/kitagry/pavise/issues/163). Rounding first makes every comparison
    exact, so all of them agree with polars.
    """
    # _compare has already refused a numpy timedelta64 bound, which numpy registers as a number
    if not isinstance(bound, (numbers.Real, Decimal)) or not pd.api.types.is_float_dtype(
        series.dtype
    ):
        return bound
    try:
        value = float(bound)
    except OverflowError:
        # Such as integers and Fractions beyond the double range; numbers.Real declares no
        # comparison with an int, though every real number supports one
        value = math.inf if bound > 0 else -math.inf  # pyright: ignore[reportOperatorIssue]
    # Masked and pyarrow float dtypes name their numpy counterpart in numpy_dtype
    float_type = getattr(series.dtype, "numpy_dtype", series.dtype).type
    # A bound beyond the column's range rounds to an infinity, without numpy warning of it
    with np.errstate(over="ignore"):
        return float(float_type(value))


def _outside_integer_dtype(series: pd.Series, bound: Any) -> bool:
    """Whether bound is an integer that a column of the series' integer dtype cannot hold."""
    if (
        not isinstance(bound, numbers.Integral)
        # numpy registers timedelta64 as an integer; _compare refuses it on number columns
        or temporal_kind(bound) is not None
        or not pd.api.types.is_integer_dtype(series.dtype)
    ):
        return False
    # Nullable and pyarrow integer dtypes name their numpy counterpart in numpy_dtype
    info = np.iinfo(getattr(series.dtype, "numpy_dtype", series.dtype))
    return not info.min <= int(bound) <= info.max


def _find_range(series: pd.Series, validator: Range, col_name: str) -> Violation:
    """Find values outside the specified range."""
    invalid_mask = _compare(series, operator.lt, validator.min, validator, col_name) | _compare(
        series, operator.gt, validator.max, validator, col_name
    )
    return Violation(
        invalid_mask, f"values must be in range [{validator.min}, {validator.max}]", str
    )


def _find_comparison(series: pd.Series, validator: Ge | Gt | Le | Lt, col_name: str) -> Violation:
    """Find values that do not satisfy the comparison against the bound."""
    violates, symbol = next(
        entry for cls, entry in _COMPARISONS.items() if isinstance(validator, cls)
    )
    invalid_mask = _compare(series, violates, validator.value, validator, col_name)
    return Violation(invalid_mask, f"values must be {symbol} {validator.value}", str)


def _is_pyarrow_backed(series: pd.Series) -> bool:
    """Whether string operations on the series run on pyarrow (RE2) instead of Python re."""
    # pd.ArrowDtype also reports storage "pyarrow"; checking the attribute avoids referencing
    # pd.ArrowDtype, which does not exist before pandas 1.5
    return getattr(series.dtype, "storage", None) in ("pyarrow", "pyarrow_numpy")


def _find_regex(series: pd.Series, validator: Regex, col_name: str) -> Violation:
    """Find values that do not match the regex pattern."""
    if _is_pyarrow_backed(series):
        try:
            # Compile the pattern as written first: wrapping can make an invalid pattern valid
            # (`a)|(b` becomes `^(?:a)|(b)$`), and the error then points into the user's text.
            # One element because pyarrow skips compiling on empty input
            pd.Series([""], dtype=series.dtype).str.count(validator.pattern)
            # Python's re must accept the pattern as well, as on the other string dtypes, so
            # RE2-only syntax like `\pL` is refused on every dtype; count does not check it
            re.compile(validator.pattern)
            # pandas' pyarrow fullmatch only adds anchors that are missing, so `^a|b$` stays
            # unanchored as a whole; group it ourselves like the polars backend does. The
            # anchored pattern matches once or not at all. count, unlike contains, does not
            # warn that a pattern has capture groups, which only matter to extract:
            # https://github.com/kitagry/pavise/issues/177
            # A null counts as a match, as na=True does elsewhere: the optional check
            # handles nulls
            matched = series.str.count(fullmatch_pattern(validator.pattern)).fillna(1) > 0
        # pyarrow's ArrowInvalid (RE2 compile errors) subclasses ValueError; matching it by
        # base class avoids importing pyarrow, which is optional
        except (re.error, ValueError) as e:
            raise invalid_pattern_error(validator.pattern, col_name, e) from e
    else:
        try:
            # na=True keeps the mask boolean (nulls are checked by the optional check, not
            # here); with the default, object columns yield None and `~` raises TypeError
            matched = series.str.fullmatch(validator.pattern, na=True)
        except re.error as e:
            raise invalid_pattern_error(validator.pattern, col_name, e) from e
    return Violation(~matched, "contains values that don't match the pattern")
