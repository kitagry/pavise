"""Validators for DataFrame column validation with Annotated types.

Validators are simple data classes that define validation rules.
The actual validation logic is implemented in backend-specific modules:
- _pandas.validator_impl for pandas
- _polars.validator_impl for polars
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any, TypeAlias

# Validators stay hashable for compatibility: code may already put them in sets or dict keys,
# as Python 3.10 did when deduplicating a union such as Annotated[int, Range(0, 10)] | None.


def _same(first: Any, second: Any) -> bool:
    """Whether two values of validators are the same: of one type (and numpy dtype) and equal."""
    if first is second:
        return True
    if type(first) is not type(second):
        return False
    if isinstance(first, (list, tuple, set, frozenset)):
        # Sets pair up in iteration order, which may tell equal sets apart but never pairs
        # unequal ones
        return len(first) == len(second) and all(map(_same, first, second))
    if isinstance(first, dict):
        return len(first) == len(second) and all(map(_same, first.items(), second.items()))
    try:
        # numpy tells its units apart by dtype only, and cannot compare some units with others
        if getattr(first, "dtype", None) != getattr(second, "dtype", None):
            return False
        return bool(first == second)
    except Exception:
        # A value that refuses to be compared, as some of numpy's and pandas' do, is the same
        # only as itself
        return False


def _hash_of(value: Any) -> int:
    """A hash that values the same by _same share, also for values Python cannot hash."""
    if isinstance(value, (list, tuple)):
        return hash((type(value), *map(_hash_of, value)))
    try:
        return hash((type(value), value))
    except TypeError:
        return hash(type(value))


class _Validator:
    """
    Validators are equal when each of their values is of the same type and equal.

    typing caches Annotated by equality, so an equal validator of another annotation stands in
    for this one: values that compare equal across types, such as 1 and 1.0, would lend a
    schema another annotation's validator, and numpy raises comparing some units with others:
    https://github.com/kitagry/pavise/issues/185
    """

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _Validator) or type(self) is not type(other):
            return NotImplemented
        return _same(self._values(), other._values())

    def __hash__(self) -> int:
        return hash((type(self), _hash_of(self._values())))

    def _values(self) -> tuple[Any, ...]:
        """The validator's dataclass fields, in order, as dataclasses compare them."""
        return tuple(getattr(self, field.name) for field in fields(self))  # pyright: ignore[reportArgumentType]


# Every bound type the backends can order a numeric or temporal column against
Bound: TypeAlias = float | Decimal | date | datetime | time | timedelta


def _require_bound(validator: object, bound: Any) -> None:
    """
    Refuse a NaN, NaT, NA or None bound, which compares with no value and so bounds nothing.

    Such a bound is a mistake in the schema (for example a bound computed from empty data),
    and the backends read it differently: https://github.com/kitagry/pavise/issues/175

    Raises:
        ValueError: if the bound is NaN, NaT, NA or None
    """
    # pandas cannot have made the bound if it is not imported, so it need not be imported here
    pandas = sys.modules.get("pandas")
    if bound is None or (pandas is not None and bound is pandas.NA):
        # pandas reads both as matching every value, and polars refuses both
        nothing = True
    elif isinstance(bound, Decimal):
        # A signaling NaN raises InvalidOperation in any comparison, even with itself
        nothing = bound.is_nan()
    else:
        try:
            # NaN and NaT, numpy's and pandas' included, are the only values unequal to
            # themselves among the bounds
            nothing = bool(bound != bound)
        except Exception:
            nothing = False
    if nothing:
        raise ValueError(
            f"{type(validator).__name__} bound {bound!r} bounds nothing: NaN, NaT, NA and None "
            "compare with no value"
        )


@dataclass(eq=False)
class Range(_Validator):
    """Validate that numeric or temporal values are within a specified range.

    Example:
        age: Annotated[int, Range(0, 150)]
        joined: Annotated[date, Range(date(2020, 1, 1), date(2020, 12, 31))]
    """

    min: Bound
    max: Bound

    def __post_init__(self) -> None:
        _require_bound(self, self.min)
        _require_bound(self, self.max)


@dataclass(eq=False)
class Ge(_Validator):
    """Validate that numeric or temporal values are greater than or equal to a bound.

    Example:
        price: Annotated[float, Ge(0)]
        created_at: Annotated[datetime, Ge(datetime(2020, 1, 1))]
    """

    value: Bound

    def __post_init__(self) -> None:
        _require_bound(self, self.value)


@dataclass(eq=False)
class Gt(_Validator):
    """Validate that numeric or temporal values are strictly greater than a bound.

    Example:
        quantity: Annotated[int, Gt(0)]
    """

    value: Bound

    def __post_init__(self) -> None:
        _require_bound(self, self.value)


@dataclass(eq=False)
class Le(_Validator):
    """Validate that numeric or temporal values are less than or equal to a bound.

    Example:
        percentage: Annotated[float, Le(100)]
    """

    value: Bound

    def __post_init__(self) -> None:
        _require_bound(self, self.value)


@dataclass(eq=False)
class Lt(_Validator):
    """Validate that numeric or temporal values are strictly less than a bound.

    Example:
        temperature: Annotated[float, Lt(1000)]
    """

    value: Bound

    def __post_init__(self) -> None:
        _require_bound(self, self.value)


@dataclass(eq=False)
class Unique(_Validator):
    """Validate that column values are unique (no duplicates).

    Example:
        user_id: Annotated[int, Unique()]
    """


@dataclass(eq=False)
class In(_Validator):
    """Validate that column values are within a set of allowed values.

    Example:
        status: Annotated[str, In(["pending", "approved", "rejected"])]
    """

    allowed_values: list


@dataclass(eq=False)
class Regex(_Validator):
    r"""Validate that string values match a regular expression pattern.

    The whole string must match (``re.fullmatch`` semantics), so ``^`` and ``$``
    anchors are optional.

    Example:
        email: Annotated[str, Regex(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')]
    """

    pattern: str


@dataclass(eq=False)
class MinLen(_Validator):
    """Validate that string values, or lists, have a minimum length.

    On a list column the length is the number of elements.

    Example:
        username: Annotated[str, MinLen(3)]
        tags: Annotated[list[str], MinLen(1)]
    """

    min_length: int


@dataclass(eq=False)
class MaxLen(_Validator):
    """Validate that string values, or lists, have a maximum length.

    On a list column the length is the number of elements.

    Example:
        username: Annotated[str, MaxLen(20)]
        tags: Annotated[list[str], MaxLen(10)]
    """

    max_length: int


@dataclass(eq=False)
class Custom(_Validator):
    """Validate using a custom validation function.

    The function should accept a single value and return True if valid, False otherwise.
    It is only given the non-null values, as the Python values of the column's dtype: nulls
    in an Optional column are not checked.

    Example:
        def is_positive(value) -> bool:
            return value > 0

        age: Annotated[int, Custom(is_positive, "must be positive")]
    """

    func: Callable[[Any], bool]
    message: str
