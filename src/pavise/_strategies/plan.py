"""What to generate for each column of a schema, read once when a strategy is created.

Every constraint is turned into bounds, lengths or a list of choices here, so that a schema the
generator cannot satisfy is rejected before any test runs.

Temporal values are handled as integers: datetimes and timedeltas in microseconds, dates in
days, all counted from the Unix epoch (or from zero for timedeltas).
"""

from __future__ import annotations

import math
import numbers
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any, Literal, get_args, get_origin

import numpy as np
from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument

from pavise._annotations import SchemaColumn, dataframe_columns, nested_column_field
from pavise._bounds import is_numpy_temporal, numpy_temporal_attoseconds, temporal_kind
from pavise._strategies.dtypes import dtype_label, dtype_spec, is_dtype, marker_annotation
from pavise.checks import DataFrameCheck, get_dataframe_checks
from pavise.validators import Custom, Ge, Gt, In, Le, Lt, MaxLen, MinLen, Range, Regex, Unique

# "object" columns hold an override's values as they are, for types the generator does not make
Kind = Literal["int", "float", "str", "bool", "datetime", "date", "timedelta", "object"]

KINDS: dict[Any, Kind] = {
    int: "int",
    float: "float",
    str: "str",
    bool: "bool",
    datetime: "datetime",
    date: "date",
    timedelta: "timedelta",
}

# Integer kinds share one generator, as integers in their own unit
INTEGER_KINDS = ("int", "datetime", "date", "timedelta")

EPOCH = datetime(1970, 1, 1)
MICROSECOND = timedelta(microseconds=1)
DAY = timedelta(days=1)


def to_microseconds(value: datetime) -> int:
    return (value - EPOCH) // MICROSECOND


def to_days(value: date) -> int:
    return (value - EPOCH.date()).days


# Temporal values stay where pandas can hold them in nanoseconds (years 1677 to 2262)
_DEFAULT_RANGES: dict[Kind, tuple[float, float]] = {
    "int": (-(2**63), 2**63 - 1),
    "float": (-math.inf, math.inf),
    "datetime": (to_microseconds(datetime(1700, 1, 1)), to_microseconds(datetime(2250, 1, 1))),
    "date": (to_days(date(1700, 1, 1)), to_days(date(2250, 1, 1))),
    "timedelta": (-36_500 * DAY // MICROSECOND, 36_500 * DAY // MICROSECOND),
}

# Code points strings are made of: the Basic Multilingual Plane without NUL and surrogates
ALPHABET_SIZE = 0xFFFF - 1 - 2048 + 1


@dataclass(frozen=True)
class ColumnPlan:
    """How to generate one column.

    ``low`` and ``high`` are inclusive bounds, in the column's unit (see the module docstring).
    ``choices``, when set, are the only values to generate, given in the same unit.
    ``capacity`` is how many distinct non-null values the column can hold.
    ``checks`` are validators only the backend can apply to a value (Custom and Regex), and
    ``pool``, when set, is the hypothesis strategy that values are drawn from instead of being
    generated with numpy: an override, or the column's Regex. ``missing_ok`` columns
    (``NotRequiredColumn``) may be left out of the DataFrame.

    ``dtype``, when set, is the pandas or polars dtype the column is annotated with: values are
    generated as for ``kind`` and the column is then given that dtype, in ``time_zone`` if set.
    ``float32`` columns hold only single-precision values, and temporal columns only multiples
    of ``step`` (a dtype in milliseconds or seconds). ``index_level`` is set for the levels of a
    pandas index (one level unless ``multi_index``), which is named ``label``.
    """

    name: str
    kind: Kind
    nullable: bool
    unique: bool
    low: float = 0
    high: float = 0
    min_len: int = 0
    max_len: int | None = None
    choices: tuple[Any, ...] | None = None
    capacity: float = math.inf
    validators: tuple[Any, ...] = ()
    checks: tuple[Any, ...] = ()
    pool: st.SearchStrategy[Any] | None = None
    missing_ok: bool = False
    dtype: Any = None
    float32: bool = False
    time_zone: str | None = None
    step: int = 1
    index_level: int | None = None
    multi_index: bool = False
    label: Any = None
    source: Any = None


@dataclass(frozen=True)
class FramePlan:
    """How to generate a DataFrame: its columns, and the constraints across them.

    ``keys`` are the unique keys of more than one column, without those holding a ``Unique``
    column, which are unique already; a key of one column makes that column unique instead.
    ``checks`` are the DataFrame checks.
    """

    columns: tuple[ColumnPlan, ...]
    keys: tuple[tuple[str, ...], ...] = ()
    checks: tuple[DataFrameCheck, ...] = ()

    def plan(self, name: str) -> ColumnPlan:
        return next(plan for plan in self.columns if plan.name == name)


def plan_frame(
    schema: type,
    overrides: Mapping[str, st.SearchStrategy[Any]] | None = None,
    backend: str = "pandas",
) -> FramePlan:
    """Plan ``schema`` for ``backend``, rejecting what cannot be generated."""
    plans = plan_columns(schema, overrides, backend)
    keys: list[tuple[str, ...]] = []
    checks: list[DataFrameCheck] = []
    for check in get_dataframe_checks(schema):
        if isinstance(check, DataFrameCheck):
            checks.append(check)
        elif len(check.columns) == 1:
            _reject_single_precision_key(plans, check.columns)
            plans = [
                replace(plan, unique=True) if plan.name == check.columns[0] else plan
                for plan in plans
            ]
        else:
            keys.append(check.columns)
    unique = {plan.name for plan in plans if plan.unique}
    keys = [key for key in dict.fromkeys(keys) if not unique & set(key)]
    for key in keys:
        _reject_single_precision_key(plans, key)
    return FramePlan(tuple(plans), tuple(keys), tuple(checks))


def _reject_single_precision_key(plans: list[ColumnPlan], key: tuple[str, ...]) -> None:
    for plan in plans:
        if plan.name in key and plan.float32:
            # Distinct values can be equal once rounded to single precision
            raise InvalidArgument(
                f"UniqueKeys {list(key)} over the single-precision column {plan.name!r} "
                "cannot be generated yet"
            )


def plan_columns(
    schema: type,
    overrides: Mapping[str, st.SearchStrategy[Any]] | None = None,
    backend: str = "pandas",
) -> list[ColumnPlan]:
    """Plan every column of ``schema``, rejecting what cannot be generated.

    ``overrides`` maps column names to the strategies their values are drawn from.
    """
    columns = dataframe_columns(schema)
    overrides = dict(overrides or {})
    for name, strategy in overrides.items():
        if name not in columns:
            raise InvalidArgument(f"overrides names {name!r}, which is not a column of the schema")
        if not isinstance(strategy, st.SearchStrategy):
            raise InvalidArgument(
                f"overrides[{name!r}] must be a hypothesis SearchStrategy, got {strategy!r}"
            )
    plans = []
    for name, column in columns.items():
        try:
            if name == INDEX and backend == "pandas":
                plans.extend(_plan_index(column, overrides.get(name)))
            else:
                plans.append(_plan_column(name, column, overrides.get(name), backend))
        except InvalidArgument as e:
            # Only a type or validator the generator does not make is worth pointing overrides
            # at, not bounds that leave no value, nor an index type pavise does not validate
            if not str(e).endswith(_UNSUPPORTED) or (name == INDEX and backend == "pandas"):
                raise
            if name not in overrides:
                raise InvalidArgument(
                    f"{e}; pass overrides={{{name!r}: ...}} with a hypothesis strategy for its "
                    "values"
                ) from None
            plans.append(_plan_as_is(schema, name, column, overrides[name], backend))
    return plans


def _plan_as_is(
    schema: type,
    name: str,
    column: SchemaColumn,
    override: st.SearchStrategy[Any],
    backend: str,
) -> ColumnPlan:
    """Plan a column holding the override's values as they are, which pavise checks."""
    from pavise.exceptions import ValidationError

    if column.nested:
        try:
            # Reports validators that have no meaning where they are written
            field = nested_column_field(schema, name, column)
        except ValidationError as e:
            raise InvalidArgument(f"column {name!r}: {e}") from None
        if backend == "pandas":
            from pavise._pandas.nested import nested_dtype as pandas_nested_dtype

            dtype: Any = pandas_nested_dtype(field)
        else:
            from pavise._polars.nested import nested_dtype as polars_nested_dtype

            dtype = polars_nested_dtype(field)
    elif isinstance(column.base_type, tuple):
        _reject_unvalidated(name, column.base_type)
        # polars holds values of several types only as objects
        dtype = None if backend == "pandas" else _polars_object()
    elif column.base_type is Any or get_origin(column.base_type) is Literal:
        dtype = None
    elif is_dtype(column.base_type):
        dtype = _dtype_instance(name, column.base_type)
    else:
        _reject_unvalidated(name, (column.base_type,))
        dtype = None
    return ColumnPlan(
        name,
        "object",
        column.nullable,
        any(isinstance(v, Unique) for v in column.validators),
        validators=tuple(column.validators),
        pool=override,
        missing_ok=column.missing_ok,
        dtype=dtype,
        source=(schema, column),
    )


def _reject_unvalidated(name: str, types: tuple[Any, ...]) -> None:
    """Reject types pavise rejects in any column, which no override can give values of."""
    unvalidated = [t for t in types if t not in KINDS]
    if unvalidated:
        raise InvalidArgument(
            f"column {name!r}: pavise does not validate "
            f"{', '.join(map(_type_name, unvalidated))} values, so no DataFrame of the schema "
            "passes validation"
        )


def _dtype_instance(name: str, dtype: Any) -> Any:
    """The dtype to give the column, for a dtype annotation the table does not map."""
    if not isinstance(dtype, type):
        return dtype
    try:
        return dtype()
    except TypeError:
        # Classes such as pl.List and pd.ArrowDtype need arguments, and a column holding only
        # nulls, or no rows, would get a dtype pavise rejects without them
        raise InvalidArgument(
            f"column {name!r}: {dtype_label(dtype)} needs arguments to make a column of; annotate "
            "the column with an instance of it instead"
        ) from None


def _polars_object() -> Any:
    import polars as pl

    return pl.Object


_UNSUPPORTED = "cannot be generated yet"


def _unsupported(name: str, what: str) -> InvalidArgument:
    return InvalidArgument(f"column {name!r}: {what} {_UNSUPPORTED}")


# The schema attribute of the pandas index; polars has no index and validates it as a column
INDEX = "__index__"


def _plan_index(column: SchemaColumn, override: st.SearchStrategy[Any] | None) -> list[ColumnPlan]:
    """Plan the levels of the pandas index, as pavise validates them."""
    from pavise._pandas.validation import (
        INDEX_LABEL,
        _extract_index_name_type_and_validators,
        index_level_label,
        index_level_type,
    )

    if column.missing_ok:
        raise InvalidArgument(
            f"column {INDEX!r}: an index that is a NotRequiredColumn cannot be generated, as "
            "pavise rejects it: the index always exists"
        )
    base_type, label, validators, nullable = _extract_index_name_type_and_validators(
        column.annotation
    )
    multi = get_origin(base_type) is tuple
    levels = get_args(base_type) if multi else (base_type,)
    if multi and label is not None and not (isinstance(label, tuple) and len(label) == len(levels)):
        # pavise rejects a MultiIndex whose names do not match the levels one by one
        raise InvalidArgument(
            f"column {INDEX!r}: a MultiIndex of {len(levels)} levels needs a tuple of "
            f"{len(levels)} names, got {label!r}"
        )
    if multi and override is not None:
        raise InvalidArgument(
            f"column {INDEX!r}: overrides cannot supply the values of a MultiIndex"
        )
    plans = []
    for level, level_type in enumerate(levels):
        level_name = label[level] if multi and isinstance(label, tuple) else None
        # Named as validation names the index, so both report a misplaced marker alike
        level_label = index_level_label(level, level_name) if multi else INDEX_LABEL
        level_type, marker = index_level_type(level_type, level_label)
        # pavise validates the index against Python types only
        if KINDS.get(level_type) is None:
            raise _unsupported(INDEX, f"{_type_name(level_type)} index")
        level_column = SchemaColumn(
            level_type, False, level_type, tuple(validators), nullable, nested=False, marker=marker
        )
        plan = _plan_column(INDEX, level_column, override, "pandas")
        plans.append(
            replace(
                plan,
                name=f"{INDEX}[{level}]" if multi else INDEX,
                index_level=level,
                multi_index=multi,
                label=label[level] if multi and label is not None else label,
            )
        )
    return plans


def _plan_column(
    name: str,
    column: SchemaColumn,
    override: st.SearchStrategy[Any] | None = None,
    backend: str = "pandas",
) -> ColumnPlan:
    base_type = column.base_type
    if column.nested:
        raise _unsupported(name, f"{_type_name(base_type)} columns")
    if isinstance(base_type, tuple):
        raise _unsupported(name, f"{' | '.join(map(_type_name, base_type))} columns")

    nullable = column.nullable
    literal: tuple[Any, ...] | None = None
    if get_origin(base_type) is Literal:
        args = get_args(base_type)
        nullable = nullable or None in args
        literal = tuple(v for v in args if v is not None)
        if not literal:
            raise _unsupported(name, f"{_type_name(base_type)} without a non-None value")
        value_types = {type(v) for v in literal}
        if len(value_types) != 1 or next(iter(value_types)) not in KINDS:
            raise _unsupported(name, f"{_type_name(base_type)} with values of mixed types")
        base_type = next(iter(value_types))
    annotation = base_type
    if column.marker is not None:
        annotation = marker_annotation(column.marker, backend) or base_type
    spec = dtype_spec(name, annotation, backend)
    kind = spec.kind if spec is not None else KINDS.get(base_type)
    if kind is None:
        raise _unsupported(name, f"{_type_name(base_type)} columns")
    if spec is not None and spec.choices is not None:
        literal = spec.choices

    float32 = spec is not None and spec.float32
    low, high = _DEFAULT_RANGES.get(kind, (0, 0))
    if spec is not None and spec.low is not None and spec.high is not None:
        low, high = max(low, spec.low), min(high, spec.high)
    min_len, max_len = 0, None
    unique = False
    allowed: list[Any] | None = None
    checks: list[Any] = []
    pool = override
    for validator in column.validators:
        validator_name = type(validator).__name__
        if isinstance(validator, Unique):
            unique = True
        elif isinstance(validator, In):
            allowed = list(validator.allowed_values)
        elif isinstance(validator, (Range, Ge, Gt, Le, Lt)):
            if kind not in _DEFAULT_RANGES:
                raise InvalidArgument(
                    f"column {name!r}: {validator_name} cannot be used on a {kind} column"
                )
            if spec is not None and spec.choices is not None:
                # pavise does not compare categoricals with bounds
                raise InvalidArgument(
                    f"column {name!r}: {validator_name} cannot be used on a "
                    f"{dtype_label(base_type)} column"
                )
            for bound, is_low, strict in _bounds(validator):
                converted = _convert_bound(
                    name, kind, validator_name, bound, is_low, strict, float32
                )
                low, high = (max(low, converted), high) if is_low else (low, min(high, converted))
        elif isinstance(validator, (MinLen, MaxLen)):
            if kind != "str":
                raise InvalidArgument(
                    f"column {name!r}: {validator_name} cannot be used on a {kind} column"
                )
            if isinstance(validator, MinLen):
                min_len = max(min_len, validator.min_length)
            else:
                max_len = (
                    validator.max_length if max_len is None else min(max_len, validator.max_length)
                )
        elif isinstance(validator, Regex):
            if kind != "str":
                raise InvalidArgument(f"column {name!r}: Regex cannot be used on a {kind} column")
            checks.append(validator)
        elif isinstance(validator, Custom):
            checks.append(validator)
        else:
            raise _unsupported(name, validator_name)

    regexes = [v for v in checks if isinstance(v, Regex)]
    if pool is None and regexes and literal is None and allowed is None:
        # Literal and In choices are only narrowed down by the checks
        pattern = regexes[0].pattern
        try:
            # from_regex only compiles the pattern when drawing, after the test has started
            re.compile(pattern)
        except re.error as e:
            raise InvalidArgument(
                f"column {name!r}: Regex({pattern!r}) cannot be generated, as Python's re "
                f"rejects it ({e}); pass overrides={{{name!r}: ...}} with a hypothesis "
                "strategy for values it accepts"
            ) from None
        pool = st.from_regex(pattern, fullmatch=True)
    if float32 and unique:
        raise InvalidArgument(
            f"column {name!r}: Unique on a {dtype_label(base_type)} column cannot be generated yet"
        )
    if spec is not None and spec.time_zone is not None:
        for validator in column.validators:
            if isinstance(validator, (Range, Ge, Gt, Le, Lt, In)):
                raise InvalidArgument(
                    f"column {name!r}: {type(validator).__name__} on a "
                    f"{dtype_label(base_type)} column cannot be generated yet"
                )
    step = 1 if spec is None else spec.step
    if step > 1:
        # Values are generated in microseconds; a coarser dtype would truncate them, breaking
        # bounds and making distinct values equal, so only its multiples are generated
        low, high = -(-int(low) // step) * step, int(high) // step * step
    plan = ColumnPlan(name, kind, nullable, unique, low, high, min_len, max_len, step=step)
    extra = {
        "validators": tuple(column.validators),
        "checks": tuple(checks),
        "pool": pool,
        "missing_ok": column.missing_ok,
        "dtype": None if spec is None else spec.dtype,
        "float32": float32,
        "time_zone": None if spec is None else spec.time_zone,
        "step": step,
    }
    if literal is not None or allowed is not None:
        candidates = literal if literal is not None else allowed
        assert candidates is not None
        if literal is not None and allowed is not None:
            candidates = [v for v in literal if v in allowed]
        choices = tuple(
            dict.fromkeys(
                converted
                for v in candidates
                if (converted := convert_value(kind, _from_numpy_temporal(v))) is not None
                and within(plan, converted)
                # A single-precision column cannot hold values that round in single precision
                and not (extra["float32"] and _float32(converted) != converted)
            )
        )
        if not choices:
            raise no_value(name)
        return ColumnPlan(
            name,
            kind,
            nullable,
            unique,
            low,
            high,
            min_len,
            max_len,
            choices,
            len(choices),
            **extra,
        )
    if low > high or (max_len is not None and min_len > max_len):
        raise no_value(name)
    return ColumnPlan(
        name, kind, nullable, unique, low, high, min_len, max_len, None, _capacity(plan), **extra
    )


def no_value(name: str) -> InvalidArgument:
    return InvalidArgument(
        f"column {name!r}: no value satisfies its validators within the values pavise generates"
    )


def _float32(value: float) -> float:
    # Values beyond single precision become infinities, without numpy warning of the overflow
    with np.errstate(over="ignore", under="ignore"):
        return float(np.float32(value))


def _float32_bound(name: str, bound: float, is_low: bool, strict: bool) -> float:
    """``bound`` as an inclusive single-precision bound.

    pandas and polars compare a single-precision column with its bounds rounded to single
    precision, whatever the bound's type, so the value a bound rounds to holds against it and a
    strict bound excludes that value, rather than the bound itself.
    """
    rounded = np.float32(_float32(bound))
    inwards = np.float32(math.inf if is_low else -math.inf)
    if strict:
        if rounded == inwards:
            # Nothing is beyond infinity
            raise no_value(name)
        # Stepping past the largest single-precision value gives infinity, without a warning
        with np.errstate(over="ignore"):
            rounded = np.nextafter(rounded, inwards)
    return float(rounded)


def _bounds(validator: Range | Ge | Gt | Le | Lt) -> list[tuple[Any, bool, bool]]:
    """The validator's bounds as (bound, is lower bound, is strict)."""
    if isinstance(validator, Range):
        return [(validator.min, True, False), (validator.max, False, False)]
    return [(validator.value, isinstance(validator, (Ge, Gt)), isinstance(validator, (Gt, Lt)))]


def _convert_bound(
    name: str, kind: Kind, validator: str, bound: Any, is_low: bool, strict: bool, float32: bool
) -> float:
    """A bound in the column's unit, made inclusive."""
    if kind in ("int", "float"):
        if temporal_kind(bound) is not None:
            # numpy registers timedelta64 as an integer, but no instant or duration bounds a
            # number: https://github.com/kitagry/pavise/issues/176
            raise _bad_bound(name, kind, validator, bound)
        if isinstance(bound, numbers.Integral):
            # Such as numpy integers, kept exact rather than going through a float
            bound = int(bound)
        elif not isinstance(bound, (numbers.Real, Decimal)):
            raise _bad_bound(name, kind, validator, bound)
    if kind == "float":
        value = _to_float(bound)
        if float32:
            return _float32_bound(name, value, is_low, strict)
        inwards = math.inf if is_low else -math.inf
        if strict and value == inwards:
            # Nothing is beyond infinity
            raise no_value(name)
        return math.nextafter(value, inwards) if strict else value
    if kind == "int":
        if not isinstance(bound, int) and math.isinf(bound):
            # Left infinite, an empty range is then reported as having no value
            return float(bound)
        if is_low:
            return int(math.floor(bound)) + 1 if strict else int(math.ceil(bound))
        return int(math.ceil(bound)) - 1 if strict else int(math.floor(bound))
    if is_numpy_temporal(bound):
        return _numpy_temporal_bound(name, kind, validator, bound, is_low, strict)
    value = convert_value(kind, bound)
    if value is None:
        if isinstance(bound, datetime) and bound.tzinfo is not None:
            raise InvalidArgument(
                f"column {name!r}: {validator} bound {bound!r} has a time zone, "
                "which cannot be generated yet"
            )
        raise _bad_bound(name, kind, validator, bound)
    if strict:
        return value + 1 if is_low else value - 1
    return value


# Attoseconds in the unit each temporal kind is generated in
_UNIT_ATTOSECONDS: dict[Kind, int] = {
    "datetime": 10**12,
    "timedelta": 10**12,
    "date": 86_400 * 10**18,
}


def _numpy_temporal_bound(
    name: str, kind: Kind, validator: str, bound: Any, is_low: bool, strict: bool
) -> int:
    """A ``np.datetime64`` or ``np.timedelta64`` bound in the column's unit, made inclusive.

    The validators compare such a bound exactly
    (https://github.com/kitagry/pavise/issues/176), so a bound between two values of the
    column's unit is rounded inwards, to the nearest value within it.
    """
    expected = "duration" if kind == "timedelta" else "instant"
    if kind not in _UNIT_ATTOSECONDS or temporal_kind(bound) != expected or np.isnat(bound):
        raise _bad_bound(name, kind, validator, bound)
    try:
        attoseconds = numpy_temporal_attoseconds(bound)
    except TypeError:
        # Durations in months or years, and bounds without a unit, which the validators refuse
        raise _bad_bound(name, kind, validator, bound) from None
    units, rest = divmod(attoseconds, _UNIT_ATTOSECONDS[kind])
    if is_low:
        return units + 1 if rest or strict else units
    return units - 1 if strict and not rest else units


def _bad_bound(name: str, kind: Kind, validator: str, bound: Any) -> InvalidArgument:
    return InvalidArgument(
        f"column {name!r}: {validator} bound {bound!r} cannot be compared with a {kind} column"
    )


def convert_value(kind: Kind, value: Any) -> Any:
    """``value`` in the column's unit, or None if the column cannot hold it."""
    if kind == "int":
        ok = isinstance(value, numbers.Integral) and not isinstance(value, bool)
        return int(value) if ok else None
    if kind == "float":
        ok = isinstance(value, numbers.Real) and not isinstance(value, bool)
        return _to_float(value) if ok else None
    if kind == "str":
        return value if isinstance(value, str) else None
    if kind == "bool":
        return value if isinstance(value, bool) else None
    if kind == "datetime":
        if isinstance(value, datetime):
            return to_microseconds(value) if value.tzinfo is None else None
        return (
            to_microseconds(datetime.combine(value, datetime.min.time()))
            if isinstance(value, date)
            else None
        )
    if kind == "date":
        if isinstance(value, datetime):
            # In reads a naive datetime at midnight as its date on a date column, and a bound at
            # midnight compares with the dates as that date does
            midnight = value.tzinfo is None and value == datetime.combine(value.date(), time())
            return to_days(value.date()) if midnight else None
        return to_days(value) if isinstance(value, date) else None
    if kind == "timedelta":
        return value // MICROSECOND if isinstance(value, timedelta) else None
    raise AssertionError(kind)


def _from_numpy_temporal(value: Any) -> Any:
    """A ``np.datetime64`` or ``np.timedelta64`` allowed by In as the datetime or timedelta In
    reads it as; other values as they are.

    Values the strategies cannot generate are dropped as None: NaT, values finer than the
    microseconds values are generated in, and durations in months or years, though In accepts
    them.
    """
    if isinstance(value, np.datetime64):
        unit, python_type = "datetime64[us]", datetime
    elif isinstance(value, np.timedelta64):
        unit, python_type = "timedelta64[us]", timedelta
    else:
        return value
    if np.isnat(value):
        return None
    try:
        micros = value.astype(unit)
    except (OverflowError, TypeError, ValueError):
        # TypeError: months and years have no fixed length in microseconds
        return None
    if micros != value:
        return None
    # A datetime or timedelta within Python's range, and an int beyond it
    as_python = micros.item()
    return as_python if isinstance(as_python, python_type) else None


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except OverflowError:
        # An int beyond the floats compares like an infinity with every float
        return math.inf if value > 0 else -math.inf


def within(plan: ColumnPlan, value: Any) -> bool:
    if plan.kind == "str":
        return plan.min_len <= len(value) and (plan.max_len is None or len(value) <= plan.max_len)
    if plan.kind == "bool":
        return True
    if plan.step > 1 and (value - plan.low) % plan.step:
        return False
    return plan.low <= value <= plan.high


def _capacity(plan: ColumnPlan) -> float:
    if plan.kind == "bool":
        return 2
    if plan.kind in INTEGER_KINDS:
        return (plan.high - plan.low) // plan.step + 1
    if plan.kind == "float":
        return float_ordinal(plan.high) - float_ordinal(plan.low) + 1
    if plan.max_len is None:
        return math.inf
    total = 0
    for length in range(plan.min_len, plan.max_len + 1):
        total += ALPHABET_SIZE**length
        if total > 2**63:
            return math.inf
    return total


def float_ordinal(value: float) -> int:
    """The position of ``value`` among all floats, so that the next float is one more.

    -0.0 and 0.0 share a position, as they compare equal.
    """
    bits = struct.unpack("<q", struct.pack("<d", value))[0]
    return bits if bits >= 0 else -(bits & 0x7FFF_FFFF_FFFF_FFFF)


def _type_name(t: Any) -> str:
    if get_origin(t) is not None:
        return str(t).replace("typing.", "")
    return getattr(t, "__name__", None) or str(t).replace("typing.", "")
