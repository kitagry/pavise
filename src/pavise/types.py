"""Type definitions for Pavise."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Generic, TypeVar

__all__ = [
    "Aware",
    "AwareDatetime",
    "Bits",
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "Naive",
    "NaiveDatetime",
    "NotRequiredColumn",
    "Sensitive",
]

T = TypeVar("T")


class NotRequiredColumn(Generic[T]):
    """
    Marker type for optional columns in Protocol schemas.

    Use this to indicate that a column may not exist in the DataFrame.
    If the column is present, it will be validated according to its type.

    Key differences:
    - Optional[T]: Column must exist, but can contain None values
    - NotRequiredColumn[T]: Column can be missing, but if present must have type T
    - NotRequiredColumn[Optional[T]]: Column can be missing, and if present can contain None

    Example:
        >>> from typing import Protocol, Optional
        >>> from pavise.pandas import DataFrame
        >>> from pavise.types import NotRequiredColumn
        >>>
        >>> class UserSchema(Protocol):
        ...     user_id: int
        ...     name: str
        ...     age: NotRequiredColumn[int]  # Column can be missing
        ...     email: NotRequiredColumn[Optional[str]]  # Missing or nullable
        >>>
        >>> # Both are valid
        >>> df1 = DataFrame[UserSchema](pd.DataFrame({"user_id": [1], "name": ["Alice"]}))
        >>> df2 = DataFrame[UserSchema](
        ...     pd.DataFrame({"user_id": [1], "name": ["Alice"], "age": [25]})
        ... )
    """

    def __class_getitem__(cls, item: type) -> type:
        """Support NotRequiredColumn[T] syntax."""

        # This is a marker type, so we just return a new class with the inner type stored
        class _NotRequiredColumn(NotRequiredColumn):
            _inner_type = item

        return _NotRequiredColumn


@dataclass(frozen=True)
class Sensitive:
    """
    Marker for a column whose values must not appear in errors, such as personal data.

    Validation errors of the column show its values as ``<hidden>`` in their messages and
    give ``pavise.exceptions.HIDDEN`` for them in ``invalid_samples`` and ``failure_cases``.
    Rows of DataFrame checks and keys of unique checks hide the column's value and keep the
    others. On the pandas index, it hides the index's values and the row labels of every
    error. The column is validated as usual.

    Example:
        >>> from typing import Annotated, Protocol
        >>> from pavise.types import Sensitive
        >>> from pavise.validators import Regex
        >>>
        >>> class UserSchema(Protocol):
        ...     email: Annotated[str, Regex(r".+@.+"), Sensitive()]
    """


@dataclass(frozen=True, repr=False)
class Bits:
    """
    Marker for an ``int`` column that accepts only signed integer dtypes of ``bits`` bits.

    ``Annotated[int, Bits(64)]`` (or its alias ``Int64``) accepts ``int64``, pandas' ``Int64``
    and ``int64[pyarrow]``, or polars' ``Int64``, and rejects other widths and unsigned integers.
    Whether the column may hold nulls is decided by ``| None`` as for other columns. The type
    stays ``int`` for type checkers, so such a schema is still compatible with one declaring
    ``int``.

    Example:
        >>> from typing import Protocol
        >>> from pavise.types import Int32, Int64
        >>>
        >>> class Orders(Protocol):
        ...     order_id: Int64
        ...     quantity: Int32 | None
    """

    bits: int

    def __post_init__(self) -> None:
        # Only ints, as typing caches Annotated by equality and 64.0 == 64
        if type(self.bits) is not int or self.bits not in (8, 16, 32, 64):
            raise ValueError(f"Bits takes 8, 16, 32 or 64, got {self.bits!r}")

    def __repr__(self) -> str:
        return f"Bits({self.bits})"


@dataclass(frozen=True)
class Naive:
    """
    Marker for a ``datetime`` column that accepts only datetime dtypes without a time zone.

    ``Annotated[datetime, Naive()]`` (or its alias ``NaiveDatetime``) accepts a datetime dtype of
    any unit without a time zone.
    """


@dataclass(frozen=True)
class Aware:
    """
    Marker for a ``datetime`` column that accepts only datetime dtypes with a time zone.

    ``Annotated[datetime, Aware()]`` (or its alias ``AwareDatetime``) accepts a datetime dtype of
    any unit and any time zone.
    """


Int8 = Annotated[int, Bits(8)]
Int16 = Annotated[int, Bits(16)]
Int32 = Annotated[int, Bits(32)]
Int64 = Annotated[int, Bits(64)]
NaiveDatetime = Annotated[datetime, Naive()]
AwareDatetime = Annotated[datetime, Aware()]
