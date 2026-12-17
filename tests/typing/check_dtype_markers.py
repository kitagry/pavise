# pyright: reportUnnecessaryTypeIgnoreComment=true
"""Type checking cases for the integer width and time zone markers, verified by pyright and
never run.

A line expected to fail carries ``# pyright: ignore[<rule>]``; if pyright stops reporting
the error there, the ignore becomes unnecessary and pyright fails.
"""

from datetime import datetime
from typing import Annotated, Protocol

from pavise.pandas import DataFrame
from pavise.types import AwareDatetime, Bits, Int32, Int64, Naive, NaiveDatetime


class Plain(Protocol):
    key: int
    at: datetime


class Aliased(Protocol):
    key: Int64
    at: NaiveDatetime


class Marked(Protocol):
    key: Annotated[int, Bits(64)]
    at: Annotated[datetime, Naive()]


class OtherWidth(Protocol):
    key: Int32
    at: AwareDatetime


class Strings(Protocol):
    key: str
    at: datetime


def takes_plain(df: DataFrame[Plain]) -> None: ...


def takes_aliased(df: DataFrame[Aliased]) -> None: ...


def check(
    aliased: DataFrame[Aliased],
    marked: DataFrame[Marked],
    plain: DataFrame[Plain],
    other: DataFrame[OtherWidth],
    strings: DataFrame[Strings],
) -> None:
    # The markers narrow dtypes at runtime only: the columns stay int and datetime to type
    # checkers, so schemas with and without them are compatible
    takes_plain(aliased)
    takes_plain(marked)
    takes_aliased(plain)
    takes_aliased(other)
    takes_aliased(strings)  # pyright: ignore[reportArgumentType]
