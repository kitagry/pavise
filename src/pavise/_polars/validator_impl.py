"""Polars-specific validator implementations."""

import math
import numbers
import operator
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any

try:
    import polars as pl
except ImportError:
    raise ImportError("Polars is not installed. Install it with: pip install pavise[polars]")

if TYPE_CHECKING:
    from polars._typing import PolarsDataType

from pavise._bounds import (
    is_numpy_temporal,
    numpy_temporal_attoseconds,
    numpy_temporal_in_unit,
    temporal_kind,
)
from pavise._regex import fullmatch_pattern, invalid_pattern_error
from pavise._violation import Violation, check_name, with_length
from pavise.exceptions import Failures, ValidationError
from pavise.validators import Custom, Ge, Gt, In, Le, Lt, MaxLen, MinLen, Range, Regex, Unique

# Maximum number of invalid sample values to show in error messages
MAX_SAMPLE_SIZE = 5


def is_pattern(name: str) -> bool:
    """Whether pl.col reads the name as a regex or wildcard instead of the column itself."""
    return name == "*" or (name.startswith("^") and name.endswith("$"))


def column_values(df: "pl.DataFrame", name: str) -> "pl.Series":
    """The column, under a name that polars does not mistake for a pattern."""
    series = df.get_column(name)
    # Series methods run as pl.col(series.name) on a one-column frame, so they would find
    # no column. Other names stay, as polars names the column in errors it raises.
    return series.rename("values") if is_pattern(name) else series


# Maps each comparison validator to the operator that detects violations and its symbol
_COMPARISONS = {
    Ge: (operator.lt, ">="),
    Gt: (operator.le, ">"),
    Le: (operator.gt, "<="),
    Lt: (operator.ge, "<"),
}

BOUND_VALIDATORS = (Range, *_COMPARISONS)

# A panic in polars is a BaseException, but where a fallback exists it too only means using it
FALLBACK_ERRORS = (Exception, pl.exceptions.PanicException)

# Bit widths of the integer dtypes; Int128 and UInt128 are missing from older polars
_INTEGER_BITS = {
    getattr(pl, name): bits
    for bits in (8, 16, 32, 64, 128)
    for name in (f"Int{bits}", f"UInt{bits}")
    if hasattr(pl, name)
}


def apply_validator(series: "pl.Series", validator: Any, col_name: str) -> None:
    """
    Apply a validator to a polars Series.

    Args:
        series: polars Series to validate
        validator: Validator instance (e.g., Range, Unique, In, Regex, MinLen, MaxLen)
        col_name: column name for error messages

    Raises:
        ValidationError: if validation fails
    """
    violation = find_violation(series, validator, col_name)
    if violation is None:
        return
    samples, total_invalid = get_invalid_samples(series, violation.mask)
    raise ValidationError.new_with_samples(
        col_name,
        violation.message,
        samples,
        total_invalid,
        violation.format_value,
        check=check_name(validator),
        failures=invalid_values(series, violation.mask),
    )


def find_violation(series: "pl.Series", validator: Any, col_name: str) -> Violation | None:
    """
    Find the values a validator rejects, or None if it accepts them all.

    Raises:
        ValidationError: if the validator cannot be applied to the series at all
    """
    try:
        return _find_violation(series, validator, col_name)
    except ValidationError as e:
        # Such as a bound on a column of strings: the validator fails as a whole
        e.check = check_name(validator)
        raise


def _find_violation(series: "pl.Series", validator: Any, col_name: str) -> Violation | None:
    if isinstance(validator, BOUND_VALIDATORS):
        require_orderable_dtype(series.dtype, validator, col_name)

    if isinstance(validator, Range):
        violation = _find_range(series, validator, col_name)
    elif isinstance(validator, (Ge, Gt, Le, Lt)):
        violation = _find_comparison(series, validator, col_name)
    elif isinstance(validator, Unique):
        violation = _find_duplicates(series)
        if violation is None:
            return None
    elif isinstance(validator, In):
        violation = Violation(
            ~is_in_values(series, validator.allowed_values), "contains values not in allowed values"
        )
    elif isinstance(validator, Regex):
        violation = _find_regex(_strings(series), validator, col_name)
    elif isinstance(validator, MinLen):
        violation = Violation(
            _strings(series).str.len_chars() < validator.min_length,
            "contains strings shorter than minimum length",
            with_length,
        )
    elif isinstance(validator, MaxLen):
        violation = Violation(
            _strings(series).str.len_chars() > validator.max_length,
            "contains strings longer than maximum length",
            with_length,
        )
    elif isinstance(validator, Custom):
        # Without return_dtype, polars cannot tell the output type when it calls func on
        # no value at all, as in an empty or all-null column. bool() because a Boolean
        # Series refuses other results, and a None would become a null that passes; pandas
        # and nested columns also judge the result by its truth value
        func = validator.func
        accepted = series.map_elements(lambda value: bool(func(value)), return_dtype=pl.Boolean)
        violation = Violation(~accepted, validator.message)
    else:
        raise ValidationError(f"Unknown validator type: {type(validator)}")

    # Comparisons leave the mask null where they cannot decide, which is no violation
    mask = violation.mask.fill_null(False)
    if not mask.any():
        return None
    return Violation(mask, violation.message, violation.format_value)


def _is_categorical(dtype: "pl.DataType") -> bool:
    return dtype in (pl.Categorical, pl.Enum)


def _strings(series: "pl.Series") -> "pl.Series":
    """
    The series as strings for the string validators: polars' ``str`` methods only take String
    columns, while a Categorical or Enum column holds strings too, as a pandas category does.
    """
    return series.cast(pl.String) if _is_categorical(series.dtype) else series


def _strings_expr(column: "pl.Expr", dtype: "pl.DataType") -> "pl.Expr":
    """``_strings`` as an expression."""
    return column.cast(pl.String) if _is_categorical(dtype) else column


def get_invalid_samples(
    series: "pl.Series", invalid_mask: "pl.Series"
) -> tuple[list[tuple[Any, Any]], int]:
    """
    Extract invalid samples and total count from an invalid mask.

    Args:
        series: polars Series being validated
        invalid_mask: Boolean mask indicating invalid values

    Returns:
        Tuple of (samples, total_invalid) where samples is a list of (index, value) tuples
    """
    # Kept apart from the values, so no row index column can clash with the column's name
    rows = invalid_mask.arg_true().head(MAX_SAMPLE_SIZE).to_list()
    values = series.filter(invalid_mask).head(MAX_SAMPLE_SIZE).to_list()
    samples = list(zip(rows, values))
    total_invalid = int(invalid_mask.sum())
    return samples, total_invalid


def invalid_values(series: "pl.Series", invalid_mask: "pl.Series") -> Failures:
    """Every value ``invalid_mask`` marks, with its row number, read only when called."""
    return lambda: list(
        zip(invalid_mask.arg_true().to_list(), series.filter(invalid_mask).to_list())
    )


def require_orderable_dtype(dtype: "pl.DataType", validator: Any, col_name: str) -> None:
    """Reject dtypes that cannot be meaningfully ordered against a bound."""
    # Utf8 would otherwise be compared with the bound as strings and silently pass
    if dtype.is_numeric() or dtype.is_temporal():
        return
    raise ValidationError(
        f"{type(validator).__name__} requires a numeric or temporal column, got {dtype}",
        column_name=col_name,
        check=check_name(validator),
    )


def _compare(
    series: "pl.Series",
    op: Callable[[Any, Any], Any],
    bound: Any,
    validator: Any,
    col_name: str,
) -> "pl.Series":
    """Compare series with a bound, reporting an incomparable bound as a ValidationError."""
    if _outside_integer_dtype(series.dtype, bound):
        # polars cannot cast such a bound to the dtype and raises OverflowError, but every
        # value lies on the same side of it as 0 does
        return series.is_not_null() & bool(op(0, bound))
    try:
        physical = _physical_bound(series.dtype, op, bound)
        if physical is not None:
            return _compare_physical(series, series.to_physical(), series.dtype, op, physical)
        return op(series, _bound_for(series.dtype, bound))
    except (TypeError, NotImplementedError, pl.exceptions.PolarsError) as e:
        raise ValidationError(
            f"{type(validator).__name__} bound {bound!r} cannot be compared with "
            f"{series.dtype} values",
            column_name=col_name,
        ) from e


def _outside_integer_dtype(dtype: "pl.DataType", bound: Any) -> bool:
    """Whether bound is an integer that a column of the integer dtype cannot hold."""
    bits = _INTEGER_BITS.get(dtype.base_type())
    # numpy registers timedelta64 as an integer; _bound_for refuses it on number columns
    if bits is None or not isinstance(bound, numbers.Integral) or temporal_kind(bound) is not None:
        return False
    if dtype.is_signed_integer():
        lowest, highest = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    else:
        lowest, highest = 0, 2**bits - 1
    return not lowest <= int(bound) <= highest


def _physical_bound(dtype: "pl.DataType", op: Callable[[Any, Any], Any], bound: Any) -> int | None:
    """
    A numpy datetime64 or timedelta64 bound on a temporal column, as an integer to compare the
    column's physical values with, or None for any other bound.

    polars refuses such bounds, or (polars < 2) truncates one finer than microseconds, while
    pandas compares them exactly, as the datetime or timedelta they name:
    https://github.com/kitagry/pavise/issues/176

    Raises:
        TypeError: if the bound cannot be compared with the column
    """
    if not is_numpy_temporal(bound) or not dtype.is_temporal():
        return None
    if temporal_kind(bound) == "instant" and dtype == pl.Date:
        unit = "D"
    elif temporal_kind(bound) == "instant" and dtype == pl.Datetime:
        if getattr(dtype, "time_zone", None) is not None:
            # A naive instant names no instant of a column with a time zone, as on pandas
            raise TypeError(f"{bound!r} has no time zone")
        unit = getattr(dtype, "time_unit", None) or "us"
    elif temporal_kind(bound) == "duration" and dtype == pl.Duration:
        unit = getattr(dtype, "time_unit", None) or "us"
    else:
        raise TypeError(f"{bound!r} is not of the column's kind")
    return numpy_temporal_in_unit(bound, unit, op)


def _compare_physical(
    column: Any,
    physical: Any,
    dtype: "pl.DataType",
    op: Callable[[Any, Any], Any],
    bound: int,
) -> Any:
    """``op`` of a column's physical values (a Series or an expression) with an integer bound."""
    # Date stores Int32 days, and polars raises OverflowError for a bound it cannot hold
    lowest, highest = (_INT32_MIN, _INT32_MAX) if dtype == pl.Date else (_INT64_MIN, _INT64_MAX)
    if not lowest <= bound <= highest:
        # Every value lies on the same side of such a bound as 0 does
        return column.is_not_null() & bool(op(0, bound))
    return op(physical, bound)


def _bound_for(dtype: "pl.DataType", bound: Any) -> Any:
    kind = temporal_kind(bound)
    if kind is not None and (dtype.is_numeric() or (kind == "instant" and dtype == pl.Duration)):
        # polars compares a duration with a number as its count, and raises its own
        # ValueError for an instant; pandas reports both as bounds it cannot compare:
        # https://github.com/kitagry/pavise/issues/176
        raise TypeError(f"{bound!r} cannot bound {dtype} values")
    if isinstance(bound, date) and not isinstance(bound, datetime) and dtype == pl.Datetime:
        # pandas stores date and datetime columns alike as datetime64 and so accepts a date
        # bound on a datetime column; read it as midnight here so both backends agree
        return datetime.combine(bound, time())
    if dtype.is_float():
        return _bound_in_float_precision(dtype, bound)
    return bound


def _bound_in_float_precision(dtype: "pl.DataType", bound: Any) -> Any:
    """
    A real bound rounded to the precision of a float column, or the bound as it is.

    polars rounds a bound to the column's precision itself, but takes an int as an integer
    literal first, which it cannot do beyond the 64-bit integers (polars < 2 misreads one up
    to 2**127 and every version raises from there on). Rounding first reads every bound as
    the pandas backend does: https://github.com/kitagry/pavise/issues/169
    """
    from decimal import Decimal

    # _bound_for has already refused a numpy timedelta64 bound, which numpy registers as a number
    if not isinstance(bound, (numbers.Real, Decimal)):
        return bound
    try:
        value = float(bound)
    except OverflowError:
        # Such as integers beyond the double range; numbers.Real declares no comparison with an
        # int, though every real number supports one
        value = math.inf if bound > 0 else -math.inf  # pyright: ignore[reportOperatorIssue]
    # polars' own cast rounds as it rounds a literal, to infinity beyond the column's range
    return pl.Series([value], dtype=pl.Float64).cast(dtype).item()


def _find_range(series: "pl.Series", validator: Range, col_name: str) -> Violation:
    """Find values outside the specified range."""
    invalid_mask = _compare(series, operator.lt, validator.min, validator, col_name) | _compare(
        series, operator.gt, validator.max, validator, col_name
    )
    return Violation(
        invalid_mask, f"values must be in range [{validator.min}, {validator.max}]", str
    )


def _comparison(validator: Ge | Gt | Le | Lt) -> tuple[Callable[[Any, Any], Any], str]:
    return next(entry for cls, entry in _COMPARISONS.items() if isinstance(validator, cls))


def _find_comparison(series: "pl.Series", validator: Ge | Gt | Le | Lt, col_name: str) -> Violation:
    """Find values that do not satisfy the comparison against the bound."""
    violates, symbol = _comparison(validator)
    invalid_mask = _compare(series, violates, validator.value, validator, col_name)
    if series.dtype.is_float():
        # Polars orders NaN above every number, so only upper bounds would catch it
        invalid_mask = invalid_mask | series.is_nan()
    return Violation(invalid_mask, f"values must be {symbol} {validator.value}", str)


_NAN = object()


def _find_duplicates(series: "pl.Series") -> Violation | None:
    message = "contains duplicate values"
    # polars cannot hash Object values, so union columns compare their Python values instead
    if series.dtype == pl.Object:
        mask = _object_duplicate_mask(series.to_list())
        if mask is None:
            return None
        return Violation(pl.Series(series.name, mask, dtype=pl.Boolean), message)
    if series.dtype.is_nested():
        frame = pl.DataFrame(comparable_columns(series, "0"))
        if frame.n_unique() == frame.height:
            return None
        return Violation(frame.is_duplicated().alias(series.name), message)
    # n_unique is far cheaper than building the per-row mask, which only the error needs.
    if series.n_unique() == series.len():
        return None
    return Violation(series.is_duplicated(), message)


def comparable_columns(series: "pl.Series", name: str) -> list["pl.Series"]:
    """
    Columns, named after ``name``, whose rows a DataFrame's ``is_duplicated`` compares as
    pavise compares the series' values, whatever the polars version.

    Older polars cannot check nested values on their own: polars 1.x has no ``is_duplicated``
    for a List or Array Series, and even in a DataFrame fails or panics on fixed-size arrays,
    on lists of temporal values or of nulls, and on lists of lists or structs. polars < 2.2
    also equates a null struct with an all-null one, while pavise counts an all-null struct as
    a non-null value. So structs become their leaf fields next to a null flag for every level,
    arrays and lists of plain values become lists of their physical values, and the other
    lists and arrays become ids of their Python values. Object values, which polars cannot
    hash, become ids of their Python values too.
    """
    dtype = series.dtype
    if dtype == pl.Struct:
        # Names come from the field positions, so field names cannot collide once flattened
        columns = [series.is_null().alias(f"{name}_null")]
        for i, field in enumerate(series.struct.fields):
            columns.extend(comparable_columns(series.struct.field(field), f"{name}_{i}"))
        return columns
    if isinstance(dtype, (pl.List, pl.Array)):
        inner = dtype.inner
        if inner is None or inner.is_nested() or inner == pl.Null:
            return [_value_ids(series).alias(name)]
        return [series.cast(pl.List(inner)).to_physical().alias(name)]
    if dtype == pl.Object:
        return [pl.Series(name, _object_ids(series.to_list()), dtype=pl.UInt32)]
    return [series.alias(name)]


def _value_ids(series: "pl.Series") -> "pl.Series":
    """Number the distinct Python values of ``series``, so that equal values share a number."""
    # Python datetimes, times and timedeltas stop at microseconds, so values apart by less
    # would share a number: their integers are compared instead
    exact = _integer_temporals(series.dtype)
    if exact != series.dtype:
        series = series.cast(exact)
    return pl.Series(_group_ids([_hashable(v) for v in series.to_list()]), dtype=pl.UInt32)


def _integer_temporals(dtype: "PolarsDataType") -> "PolarsDataType":
    """``dtype`` with every temporal type in it replaced by the integer that stores it."""
    if isinstance(dtype, pl.Struct):
        return pl.Struct({f.name: _integer_temporals(f.dtype) for f in dtype.fields})
    if isinstance(dtype, pl.List) and dtype.inner is not None:
        return pl.List(_integer_temporals(dtype.inner))
    if isinstance(dtype, pl.Array) and dtype.inner is not None:
        return pl.Array(_integer_temporals(dtype.inner), dtype.size)
    if dtype.is_temporal():
        return pl.Int32() if dtype == pl.Date else pl.Int64()
    return dtype


def _group_ids(keys: list[Any]) -> list[int]:
    """Number the distinct keys, so that equal keys share a number."""
    ids: dict[Any, int] = {}
    try:
        return [ids.setdefault(key, len(ids)) for key in keys]
    except TypeError:
        pass
    # Unhashable values such as lists and dicts can only be grouped by equality
    groups: list[Any] = []
    group_ids = []
    for key in keys:
        group_id = next((i for i, g in enumerate(groups) if g == key), len(groups))
        if group_id == len(groups):
            groups.append(key)
        group_ids.append(group_id)
    return group_ids


def _hashable(value: Any) -> Any:
    """A hashable stand-in for a nested value, equal for values polars counts as equal."""
    if isinstance(value, list):
        return tuple(_hashable(v) for v in value)
    if isinstance(value, dict):
        # Field order is fixed by the dtype, so the values alone tell structs apart
        return (dict, tuple(_hashable(v) for v in value.values()))
    # NaN is never equal to itself in Python; key it as one value, as polars does
    if isinstance(value, float) and math.isnan(value):
        return _NAN
    return value


def _object_ids(values: list[Any]) -> list[int]:
    """Number the distinct Python values, as polars cannot hash Object values."""
    # NaN is never equal to itself in Python; key it as one value, as polars and pandas do
    return _group_ids([_NAN if isinstance(v, float) and math.isnan(v) else v for v in values])


def _object_duplicate_mask(values: list[Any]) -> list[bool] | None:
    """Return which values occur more than once, or None if all are distinct."""
    group_ids = _object_ids(values)
    sizes = Counter(group_ids)
    if len(sizes) == len(group_ids):
        return None
    return [sizes[i] > 1 for i in group_ids]


def _find_regex(series: "pl.Series", validator: Regex, col_name: str) -> Violation:
    """Find values that do not match the regex pattern."""
    try:
        # Compile the pattern as written first: wrapping can make an invalid pattern valid
        # (`a)|(b` becomes `^(?:a)|(b)$`), and the engine's error then quotes the user's text
        pl.Series([""], dtype=pl.Utf8).str.contains(validator.pattern)
        invalid_mask = ~series.str.contains(fullmatch_pattern(validator.pattern))
    except pl.exceptions.ComputeError as e:
        raise invalid_pattern_error(validator.pattern, col_name, e) from e
    return Violation(invalid_mask, "contains values that don't match the pattern")


_EPOCH = datetime(1970, 1, 1)
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1
_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1
_NANOS_PER_UNIT = {
    "W": 7 * 86_400 * 10**9,
    "D": 86_400 * 10**9,
    "h": 3_600 * 10**9,
    "m": 60 * 10**9,
    "s": 10**9,
    "ms": 10**6,
    "us": 10**3,
    "ns": 1,
}


def _physical_in_values(dtype: "pl.DataType", values: Any) -> list[int] | None:
    """
    The allowed values of In as the integers a Datetime or Duration column stores, or None for
    other dtypes.

    On a Datetime column a date means midnight of that day, as a date bound does, and only
    datetimes whose time zone awareness matches the column's can match. Comparing the stored
    integers fixes this across polars versions, whose is_in decides it differently: polars 1.0
    reads a naive value as UTC on a tz-aware column, misses values of another time unit, and
    wraps values outside the column's range around to other dates, while later versions refuse
    all three. is_in with a Series of the column's dtype, which would keep the unit, is
    deprecated in later versions: https://github.com/pola-rs/polars/issues/22149
    """
    if dtype == pl.Date:
        return _physical_date_in_values(values)
    if dtype == pl.Datetime:
        aware = getattr(dtype, "time_zone", None) is not None
        to_nanos = lambda value: _epoch_nanos(_bound_for(dtype, value), aware)  # noqa: E731
    elif dtype == pl.Duration:
        to_nanos = _duration_nanos
    else:
        return None
    nanos_per_stored = _NANOS_PER_UNIT[getattr(dtype, "time_unit", None) or "us"]
    physical = []
    for value in values:
        nanos = to_nanos(value)
        # A value finer than the column's unit equals none of its values
        if nanos is None or nanos % nanos_per_stored:
            continue
        stored = nanos // nanos_per_stored
        if _INT64_MIN <= stored <= _INT64_MAX:
            physical.append(stored)
    return physical


_NANOS_PER_DAY = _NANOS_PER_UNIT["D"]
_ATTOSECONDS_PER_NANO = 10**9
_EPOCH_DATE = _EPOCH.date()


def _physical_date_in_values(values: Any) -> list[int]:
    """
    The allowed values of In as the days since the epoch that a Date column stores.

    A naive datetime at midnight is the date of that day, as with pandas, and other datetimes
    match no date (https://github.com/kitagry/pavise/issues/147). polars' is_in refuses a
    datetime on a Date column.
    """
    days = []
    for value in values:
        if isinstance(value, date) and not isinstance(value, datetime):
            days.append((value - _EPOCH_DATE).days)
            continue
        nanos = _epoch_nanos(value, aware=False)
        if nanos is not None and nanos % _NANOS_PER_DAY == 0:
            days.append(nanos // _NANOS_PER_DAY)
    # Date stores days as Int32, so is_in refuses a value it cannot hold
    return [day for day in days if _INT32_MIN <= day <= _INT32_MAX]


def _epoch_nanos(value: Any, aware: bool) -> int | None:
    """Nanoseconds since the epoch, or None for a value no datetime of the awareness can equal."""
    if isinstance(value, datetime):
        if (value.tzinfo is not None) != aware:
            return None
        epoch = _EPOCH.replace(tzinfo=UTC) if aware else _EPOCH
        micros = (value - epoch) // timedelta(microseconds=1)
        if not isinstance(micros, int):  # pandas NaT, a datetime that names no instant
            return None
        # pandas Timestamps carry nanoseconds that datetime arithmetic drops
        return micros * 1000 + getattr(value, "nanosecond", 0)
    # Checked by name so that polars, which can run without numpy, need not import it
    if type(value).__module__ == "numpy" and type(value).__name__ == "datetime64" and not aware:
        import numpy as np

        if np.isnat(value):
            return None
        unit, count = np.datetime_data(value.dtype)
        if unit in ("Y", "M"):  # of uneven length, so count them in days
            value, unit, count = value.astype("datetime64[D]"), "D", 1
        if unit not in _NANOS_PER_UNIT:  # finer than nanoseconds, so near the epoch only
            return None
        return int(value.astype("int64")) * count * _NANOS_PER_UNIT[unit]
    return None


def _duration_nanos(value: Any) -> int | None:
    """
    The length of a duration in nanoseconds, or None for a value no Duration value can equal.

    As with pandas, a np.timedelta64 equals a timedelta of the same length whatever its unit,
    while NaT and durations in months or years, which have no fixed length, equal nothing.
    polars' is_in refuses some np.timedelta64 units and, in polars 1.0, all of them:
    https://github.com/kitagry/pavise/issues/184
    """
    # pandas Timedeltas carry nanoseconds that timedelta arithmetic drops
    if hasattr(value, "to_timedelta64"):
        value = value.to_timedelta64()
    elif isinstance(value, timedelta):
        return value // timedelta(microseconds=1) * 1000
    # Checked by name so that polars, which can run without numpy, need not import it
    if type(value).__module__ != "numpy" or type(value).__name__ != "timedelta64":
        return None
    import numpy as np

    if np.isnat(value):
        return None
    try:
        attoseconds = numpy_temporal_attoseconds(value)
    except TypeError:  # months and years
        return None
    nanos, finer = divmod(attoseconds, _ATTOSECONDS_PER_NANO)
    return None if finer else nanos


def is_in_values(series: "pl.Series", values: Any) -> "pl.Series":
    """Return which values of ``series`` are in ``values``; nulls stay null, as with is_in."""
    physical = _physical_in_values(series.dtype, values)
    if physical is not None:
        return series.to_physical().is_in(physical).alias(series.name)
    if series.dtype != pl.Object:
        try:
            return series.is_in(values)
        except (TypeError, pl.exceptions.InvalidOperationError):
            # TypeError: values of several types cannot form the one polars Series is_in needs.
            # InvalidOperationError: is_in refuses values of another dtype than the column.
            pass
    # polars' is_in cannot check Object columns, so compare the Python values instead
    allowed = list(values)
    try:
        allowed_set: set | None = set(allowed)
    except TypeError:
        allowed_set = None

    def contains(value: Any) -> bool:
        # A set lookup keeps large allowed lists cheap; unhashable values need the list scan
        if allowed_set is not None:
            try:
                return value in allowed_set
            except TypeError:
                pass
        return value in allowed

    return pl.Series(
        series.name,
        [None if value is None else contains(value) for value in series.to_list()],
        dtype=pl.Boolean,
    )


def passing_expr(column: "pl.Expr", dtype: "pl.DataType", validator: Any) -> "pl.Expr | None":
    """
    Build an expression that is true exactly when ``find_violation`` would find nothing, so
    many validators can be evaluated in one query.

    Returns None when only ``find_violation`` itself can decide: for Custom, for Object
    columns, and when it fails for the dtype alone, so that it raises its own error. Also for
    Unique: its n_unique is as fast alone, and slower on the streaming engine than on one core.
    """
    if dtype == pl.Object or isinstance(validator, (Custom, Unique)):
        return None
    empty = pl.Series("", [], dtype=dtype)
    try:
        find_violation(empty, validator, "")
    except FALLBACK_ERRORS:  # it raises the same again on the real column
        return None

    if isinstance(validator, Range):
        invalid = _compare_expr(column, dtype, operator.lt, validator.min) | _compare_expr(
            column, dtype, operator.gt, validator.max
        )
    elif isinstance(validator, (Ge, Gt, Le, Lt)):
        violates = _comparison(validator)[0]
        invalid = _compare_expr(column, dtype, violates, validator.value)
        if dtype.is_float():
            invalid = invalid | column.is_nan()
    elif isinstance(validator, In):
        invalid = is_in_expr(column, dtype, validator.allowed_values)
        if invalid is None:
            return None
        invalid = ~invalid
    elif isinstance(validator, Regex):
        invalid = ~_strings_expr(column, dtype).str.contains(fullmatch_pattern(validator.pattern))
    elif isinstance(validator, MinLen):
        invalid = _strings_expr(column, dtype).str.len_chars() < validator.min_length
    elif isinstance(validator, MaxLen):
        invalid = _strings_expr(column, dtype).str.len_chars() > validator.max_length
    else:
        return None
    return ~invalid.fill_null(False).any()


def _compare_expr(
    column: "pl.Expr", dtype: "pl.DataType", op: Callable[[Any, Any], Any], bound: Any
) -> "pl.Expr":
    """``_compare`` as an expression."""
    if _outside_integer_dtype(dtype, bound):
        return column.is_not_null() & bool(op(0, bound))
    physical = _physical_bound(dtype, op, bound)
    if physical is not None:
        return _compare_physical(column, column.to_physical(), dtype, op, physical)
    return op(column, _bound_for(dtype, bound))


def is_in_expr(column: "pl.Expr", dtype: "pl.DataType", values: Any) -> "pl.Expr | None":
    """``is_in`` as an expression, or None when only ``is_in_values`` can check the values."""
    physical = _physical_in_values(dtype, values)
    if physical is not None:
        return column.to_physical().is_in(physical)
    try:
        pl.Series("", [], dtype=dtype).is_in(values)
    except FALLBACK_ERRORS:
        # is_in_values falls back for these, or raises the same again in the column's turn
        return None
    return column.is_in(values)
