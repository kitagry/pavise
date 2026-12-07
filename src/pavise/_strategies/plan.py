"""What to generate for each column of a schema, read once when a strategy is created.

Every constraint is turned into bounds, lengths or a list of choices here, so that a schema the
generator cannot satisfy is rejected before any test runs.

Temporal values are handled as integers: datetimes and timedeltas in microseconds, dates in
days, all counted from the Unix epoch (or from zero for timedeltas).
"""

from __future__ import annotations

import math
import numbers
import struct
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, get_args, get_origin

from hypothesis.errors import InvalidArgument

from pavise._annotations import SchemaColumn, dataframe_columns
from pavise.checks import UniqueCheck, get_dataframe_checks
from pavise.validators import Ge, Gt, In, Le, Lt, MaxLen, MinLen, Range, Unique

Kind = Literal["int", "float", "str", "bool", "datetime", "date", "timedelta"]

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


def plan_columns(schema: type) -> list[ColumnPlan]:
    """Plan every column of ``schema``, rejecting what cannot be generated."""
    for check in get_dataframe_checks(schema):
        if isinstance(check, UniqueCheck):
            raise InvalidArgument(
                f"UniqueKeys {list(check.columns)} cannot be generated yet; "
                "generating DataFrame-level checks is not supported"
            )
        raise InvalidArgument(
            f"dataframe check {check.name!r} cannot be generated yet; "
            "generating DataFrame-level checks is not supported"
        )
    return [_plan_column(name, column) for name, column in dataframe_columns(schema).items()]


def _unsupported(name: str, what: str) -> InvalidArgument:
    return InvalidArgument(f"column {name!r}: {what} cannot be generated yet")


def _plan_column(name: str, column: SchemaColumn) -> ColumnPlan:
    if name == "__index__":
        raise _unsupported(name, "the index")
    if column.missing_ok:
        raise _unsupported(name, "NotRequiredColumn")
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
    kind = KINDS.get(base_type)
    if kind is None:
        raise _unsupported(name, f"{_type_name(base_type)} columns")

    low, high = _DEFAULT_RANGES.get(kind, (0, 0))
    min_len, max_len = 0, None
    unique = False
    allowed: list[Any] | None = None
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
            for bound, is_low, strict in _bounds(validator):
                converted = _convert_bound(name, kind, validator_name, bound, is_low, strict)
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
        else:
            raise _unsupported(name, validator_name)

    plan = ColumnPlan(name, kind, nullable, unique, low, high, min_len, max_len)
    if literal is not None or allowed is not None:
        candidates = literal if literal is not None else allowed
        assert candidates is not None
        if literal is not None and allowed is not None:
            candidates = [v for v in literal if v in allowed]
        choices = tuple(
            dict.fromkeys(
                converted
                for v in candidates
                if (converted := _convert_choice(kind, v)) is not None and _within(plan, converted)
            )
        )
        if not choices:
            raise _no_value(name)
        return ColumnPlan(
            name, kind, nullable, unique, low, high, min_len, max_len, choices, len(choices)
        )
    if low > high or (max_len is not None and min_len > max_len):
        raise _no_value(name)
    return ColumnPlan(
        name, kind, nullable, unique, low, high, min_len, max_len, None, _capacity(plan)
    )


def _no_value(name: str) -> InvalidArgument:
    return InvalidArgument(
        f"column {name!r}: no value satisfies its validators within the values pavise generates"
    )


def _bounds(validator: Range | Ge | Gt | Le | Lt) -> list[tuple[Any, bool, bool]]:
    """The validator's bounds as (bound, is lower bound, is strict)."""
    if isinstance(validator, Range):
        return [(validator.min, True, False), (validator.max, False, False)]
    return [(validator.value, isinstance(validator, (Ge, Gt)), isinstance(validator, (Gt, Lt)))]


def _convert_bound(
    name: str, kind: Kind, validator: str, bound: Any, is_low: bool, strict: bool
) -> float:
    """A bound in the column's unit, made inclusive."""
    if kind in ("int", "float"):
        if isinstance(bound, numbers.Integral):
            # Such as numpy integers, kept exact rather than going through a float
            bound = int(bound)
        elif not isinstance(bound, (numbers.Real, Decimal)) or math.isnan(bound):
            raise _bad_bound(name, kind, validator, bound)
    if kind == "float":
        value = _to_float(bound)
        return math.nextafter(value, math.inf if is_low else -math.inf) if strict else value
    if kind == "int":
        if not isinstance(bound, int) and math.isinf(bound):
            # Left infinite, an empty range is then reported as having no value
            return float(bound)
        if is_low:
            return int(math.floor(bound)) + 1 if strict else int(math.ceil(bound))
        return int(math.ceil(bound)) - 1 if strict else int(math.floor(bound))
    value = _convert_value(kind, bound)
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


def _bad_bound(name: str, kind: Kind, validator: str, bound: Any) -> InvalidArgument:
    return InvalidArgument(
        f"column {name!r}: {validator} bound {bound!r} cannot be compared with a {kind} column"
    )


def _convert_value(kind: Kind, value: Any) -> Any:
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
        ok = isinstance(value, date) and not isinstance(value, datetime)
        return to_days(value) if ok else None
    if kind == "timedelta":
        return value // MICROSECOND if isinstance(value, timedelta) else None
    raise AssertionError(kind)


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except OverflowError:
        # An int beyond the floats compares like an infinity with every float
        return math.inf if value > 0 else -math.inf


def _convert_choice(kind: Kind, value: Any) -> Any:
    """An allowed value in the column's unit, or None if the column cannot hold it."""
    if kind == "datetime" and not isinstance(value, datetime):
        # polars does not match a date in a datetime column, and pandas is deprecating it
        return None
    return _convert_value(kind, value)


def _within(plan: ColumnPlan, value: Any) -> bool:
    if plan.kind == "str":
        return plan.min_len <= len(value) and (plan.max_len is None or len(value) <= plan.max_len)
    if plan.kind == "bool":
        return True
    return plan.low <= value <= plan.high


def _capacity(plan: ColumnPlan) -> float:
    if plan.kind == "bool":
        return 2
    if plan.kind in INTEGER_KINDS:
        return plan.high - plan.low + 1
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
