"""Tests for pavise.columns, the names of a schema's columns as validation reads them."""

from dataclasses import dataclass
from typing import Annotated, ClassVar, Protocol, TypedDict

import pytest

from pavise import columns
from pavise.exceptions import ValidationError
from pavise.types import NotRequiredColumn


class Base(Protocol):
    id: int


class User(Base, Protocol):
    __index__: Annotated[int, "uid"]
    name: str
    nick: NotRequiredColumn[str]
    VERSION: ClassVar[int] = 1

    @property
    def age(self) -> int: ...


def test_columns_are_read_as_validation_reads_them():
    """Inherited columns first, property columns in, ClassVar and the index out"""
    assert columns(User) == ("id", "name", "nick", "age")


class Row(TypedDict):
    a: int
    b: str


@dataclass
class Record:
    b: str
    a: int


@pytest.mark.parametrize(("schema", "expected"), [(Row, ("a", "b")), (Record, ("b", "a"))])
def test_columns_of_typeddict_and_dataclass_schemas(schema: type, expected: tuple[str, ...]):
    assert columns(schema) == expected


def test_columns_reject_a_member_no_column_can_be():
    class Broken(Protocol):
        a: int

        def helper(self) -> int: ...

    with pytest.raises(ValidationError):
        columns(Broken)
