"""Tests for unique keys declared with the UniqueKeys marker on the polars backend."""

from dataclasses import InitVar, dataclass
from typing import Any, ClassVar, Literal, Protocol

import pytest

pytest.importorskip("polars")

import future_annotations_schemas
import polars as pl

from pavise.checks import Key, UniqueKeys
from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, LazyFrame
from pavise.types import NotRequiredColumn


class ActivityColumns(Protocol):
    id: int
    user_id: int
    date: str


class Activity(ActivityColumns, UniqueKeys[Key[Literal["id"]]], Protocol): ...


class DailyActivity(ActivityColumns, UniqueKeys[Key[Literal["user_id", "date"]]], Protocol): ...


class StrictActivity(
    ActivityColumns,
    UniqueKeys[Key[Literal["id"]] | Key[Literal["date", "user_id"]]],
    Protocol,
): ...


def test_unique_keys_passes_when_keys_are_distinct():
    df = pl.DataFrame({"id": [1, 2], "user_id": [1, 1], "date": ["d1", "d2"]})

    result = DataFrame[StrictActivity](df, strict=True)

    assert result.height == 2


def test_unique_keys_checks_single_column_key():
    df = pl.DataFrame({"id": [1, 1], "user_id": [1, 2], "date": ["d", "d"]})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[Activity](df)

    assert str(exc_info.value) == (
        "Columns ('id',) must be unique, found 1 duplicate key"
        "\n\nSample duplicate keys (showing first 1 of 1):"
        "\n  {'id': 1}: rows [0, 1]"
    )


def test_unique_keys_checks_composite_key():
    df = pl.DataFrame({"id": [1, 2], "user_id": [1, 1], "date": ["d", "d"]})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[DailyActivity](df)

    assert str(exc_info.value) == (
        "Columns ('user_id', 'date') must be unique, found 1 duplicate key"
        "\n\nSample duplicate keys (showing first 1 of 1):"
        "\n  {'user_id': 1, 'date': 'd'}: rows [0, 1]"
    )


def test_unique_keys_checks_every_key():
    df = pl.DataFrame({"id": [1, 2], "user_id": [1, 1], "date": ["d", "d"]})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[StrictActivity](df)

    assert str(exc_info.value).startswith("Columns ('user_id', 'date') must be unique")


def test_unique_keys_are_inherited_by_child_protocols():
    class Child(Activity, Protocol):
        steps: int

    df = pl.DataFrame({"id": [1, 1], "user_id": [1, 2], "date": ["d", "d"], "steps": [1, 2]})

    with pytest.raises(ValidationError, match=r"Columns \('id',\) must be unique"):
        DataFrame[Child](df)


def test_make_empty_passes_unique_keys():
    result = DataFrame[StrictActivity].make_empty()

    assert result.height == 0


def test_lazyframe_checks_unique_keys_on_collect():
    lf = LazyFrame[Activity](pl.LazyFrame({"id": [1, 1], "user_id": [1, 2], "date": ["d", "d"]}))

    with pytest.raises(ValidationError, match=r"Columns \('id',\) must be unique"):
        lf.collect()


@dataclass
class ClassVarKeyed(UniqueKeys[Key[Literal["kind"]]]):
    id: int
    kind: ClassVar[str] = "user"


@dataclass
class InitVarKeyed(UniqueKeys[Key[Literal["id", "check"]]]):
    id: int
    check: InitVar[bool] = False


class ClassVarKeyedProtocol(UniqueKeys[Key[Literal["kind"]]], Protocol):
    id: int
    kind: ClassVar[str]


class AnnotatedBase:
    id: int


@dataclass
class NonDataclassBaseKeyed(AnnotatedBase, UniqueKeys[Key[Literal["id"]]]):
    name: str


@dataclass
class PropertyKeyed(UniqueKeys[Key[Literal["kind"]]]):
    id: int

    @property
    def kind(self) -> str:
        return "user"


@pytest.mark.parametrize(
    ("schema", "column"),
    [
        pytest.param(ClassVarKeyed, "kind", id="ClassVar"),
        pytest.param(PropertyKeyed, "kind", id="dataclass-property"),
        pytest.param(InitVarKeyed, "check", id="InitVar"),
        pytest.param(ClassVarKeyedProtocol, "kind", id="Protocol-ClassVar"),
        pytest.param(future_annotations_schemas.KindKeyedUserData, "kind", id="string-ClassVar"),
        pytest.param(NonDataclassBaseKeyed, "id", id="non-dataclass-base"),
    ],
)
def test_unique_keys_rejects_a_key_that_is_not_a_dataclass_column(schema: type, column: str):
    df = pl.DataFrame({"id": [1, 2]})

    with pytest.raises(ValueError) as exc_info:
        DataFrame[schema](df)

    assert str(exc_info.value) == (
        f"UniqueKeys: column {column!r} is not in schema {schema.__name__}; "
        "ClassVar, InitVar, properties outside a Protocol and annotations of non-dataclass "
        "bases are not columns"
    )


def test_lazyframe_rejects_a_key_that_is_not_a_dataclass_column():
    with pytest.raises(ValueError, match="UniqueKeys: column 'kind' is not in schema"):
        LazyFrame[ClassVarKeyed](pl.LazyFrame({"id": [1, 2]}))


class PropertyKeyedProtocol(UniqueKeys[Key[Literal["id"]]], Protocol):
    @property
    def id(self) -> int: ...


def test_unique_keys_accepts_a_property_column():
    with pytest.raises(ValidationError, match=r"Columns \('id',\) must be unique"):
        DataFrame[PropertyKeyedProtocol](pl.DataFrame({"id": [1, 1]}))


@dataclass
class NotRequiredKeyed(UniqueKeys[Key[Literal["id", "kind"]]]):
    id: int
    kind: NotRequiredColumn[str]


def test_unique_keys_skips_a_dataclass_key_column_that_may_be_missing_and_is_absent():
    result = DataFrame[NotRequiredKeyed](pl.DataFrame({"id": [1, 1]}))

    assert len(result) == 2


class AnyKeyed(UniqueKeys[Key[Literal["v"]]], Protocol):
    v: Any | None


class AnyPairKeyed(UniqueKeys[Key[Literal["v", "w"]]], Protocol):
    v: Any | None
    w: int


# polars < 1.2 stores an all-null struct as a null row, so it cannot express the inputs
requires_struct_validity = pytest.mark.skipif(
    pl.Series([{"a": None}], dtype=pl.Struct({"a": pl.Int64})).null_count() > 0,
    reason="this polars cannot tell a null struct from an all-null one: both inputs become null",
)


@requires_struct_validity
def test_unique_keys_tells_null_struct_from_all_null_struct():
    """An all-null struct is a non-null key, as it is a non-null value for Unique"""
    df = pl.DataFrame({"v": pl.Series([{"a": None}, None], dtype=pl.Struct({"a": pl.Int64}))})

    result = DataFrame[AnyKeyed](df)

    assert result.height == 2


@requires_struct_validity
def test_unique_keys_tells_null_from_all_null_in_nested_struct():
    struct = pl.Struct({"a": pl.Struct({"b": pl.Int64})})
    df = pl.DataFrame({"v": pl.Series([{"a": {"b": None}}, {"a": None}, None], dtype=struct)})

    result = DataFrame[AnyKeyed](df)

    assert result.height == 3


@requires_struct_validity
def test_unique_keys_reports_null_struct_keys_as_null():
    struct = pl.Struct({"a": pl.Int64})
    df = pl.DataFrame({"v": pl.Series([None, {"a": None}, None, {"a": None}], dtype=struct)})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyKeyed](df)

    assert str(exc_info.value) == (
        "Columns ('v',) must be unique, found 2 duplicate keys"
        "\n\nSample duplicate keys (showing first 2 of 2):"
        "\n  {'v': None}: rows [0, 2]"
        "\n  {'v': {'a': None}}: rows [1, 3]"
    )


def test_unique_keys_accepts_distinct_array_keys():
    df = pl.DataFrame({"v": pl.Series([[1, 2], [1, 3]], dtype=pl.Array(pl.Int64, 2))})

    result = DataFrame[AnyKeyed](df)

    assert result.height == 2


def test_unique_keys_rejects_duplicate_array_keys():
    df = pl.DataFrame(
        {
            "v": pl.Series([[1, 2], [1, 3], [1, 2]], dtype=pl.Array(pl.Int64, 2)),
            "w": [1, 1, 1],
        }
    )

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyPairKeyed](df)

    assert str(exc_info.value) == (
        "Columns ('v', 'w') must be unique, found 1 duplicate key"
        "\n\nSample duplicate keys (showing first 1 of 1):"
        "\n  {'v': [1, 2], 'w': 1}: rows [0, 2]"
    )


def test_unique_keys_rejects_duplicate_list_of_struct_keys():
    df = pl.DataFrame({"v": pl.Series([[{"a": 1}], [{"a": 2}], [{"a": 1}]]), "w": [1, 1, 1]})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyPairKeyed](df)

    assert str(exc_info.value) == (
        "Columns ('v', 'w') must be unique, found 1 duplicate key"
        "\n\nSample duplicate keys (showing first 1 of 1):"
        "\n  {'v': [{'a': 1}], 'w': 1}: rows [0, 2]"
    )


def test_unique_keys_accepts_struct_keys_that_differ_in_other_key_column():
    struct = pl.Struct({"x": pl.Array(pl.Int64, 2)})
    df = pl.DataFrame({"v": pl.Series([{"x": [1, 2]}, {"x": [1, 2]}], dtype=struct), "w": [1, 2]})

    result = DataFrame[AnyPairKeyed](df)

    assert result.height == 2


def test_unique_keys_tells_nested_temporal_keys_apart_by_a_nanosecond():
    """Python times stop at microseconds; polars keeps nanoseconds"""
    dtype = pl.List(pl.Struct({"a": pl.Time}))
    df = pl.DataFrame({"v": pl.Series([[{"a": 0}], [{"a": 1}]]).cast(dtype), "w": [1, 1]})

    result = DataFrame[AnyPairKeyed](df)

    assert result.height == 2


def test_unique_keys_rejects_duplicate_object_keys():
    """polars cannot hash Object values, so their Python values are compared"""
    df = pl.DataFrame({"v": pl.Series([{1}, {2}, {1}], dtype=pl.Object)})

    with pytest.raises(ValidationError) as exc_info:
        DataFrame[AnyKeyed](df)

    assert str(exc_info.value) == (
        "Columns ('v',) must be unique, found 1 duplicate key"
        "\n\nSample duplicate keys (showing first 1 of 1):"
        "\n  {'v': {1}}: rows [0, 2]"
    )


def test_unique_keys_accepts_distinct_object_keys():
    df = pl.DataFrame({"v": pl.Series([{1}, {2}], dtype=pl.Object)})

    result = DataFrame[AnyKeyed](df)

    assert result.height == 2
