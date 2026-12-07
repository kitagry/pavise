"""Columns of types the generator does not make, given values through overrides."""

from dataclasses import dataclass, make_dataclass
from decimal import Decimal
from typing import Annotated, Any, Literal, Protocol, TypedDict

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from hypothesis import find, given, settings
from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument

from pavise._strategies.strategy import Backend, dataframes
from pavise.checks import Key, UniqueKeys
from pavise.validators import Custom, MaxLen, Unique

BACKENDS: list[Backend] = ["pandas", "polars"]
QUICK = settings(max_examples=30, database=None, deadline=None)


def column(df: Any, name: str) -> list[Any]:
    """A column's values as Python objects, with nulls as None."""
    if isinstance(df, pl.DataFrame):
        # polars before 1.2 lists a null struct as a struct of nulls, so nulls come from is_null
        series = df[name]
        return [None if null else v for v, null in zip(series.to_list(), series.is_null())]
    return [None if v is None or v is pd.NA else _plain(v) for v in df[name].tolist()]


def _plain(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def draw_all(strategy: Any) -> list[Any]:
    drawn: list[Any] = []

    @QUICK
    @given(strategy)
    def collect(df: Any) -> None:
        drawn.append(df)

    collect()
    return drawn


class Point(TypedDict):
    x: int
    y: int


@dataclass
class Size:
    width: int
    height: int


class ShapeSchema(Protocol):
    tags: Annotated[list[str], MaxLen(3)]
    point: Point
    size: Size | None
    value: int | str
    anything: Any


OVERRIDES = {
    "tags": st.lists(st.text(max_size=5), max_size=5),
    "point": st.fixed_dictionaries({"x": st.integers(0, 9), "y": st.integers(0, 9)}),
    "size": st.builds(Size, st.integers(0, 9), st.integers(0, 9)),
    "value": st.one_of(st.integers(0, 9), st.text(max_size=3)),
    "anything": st.integers(0, 9),
}


@pytest.mark.parametrize("backend", BACKENDS)
def test_overrides_give_columns_of_types_the_generator_does_not_make(backend: Backend):
    strategy = dataframes(ShapeSchema, backend, overrides=OVERRIDES)

    for df in draw_all(strategy):
        assert all(len(tags) <= 3 for tags in column(df, "tags"))
        assert all(set(p) == {"x", "y"} for p in column(df, "point"))
        assert all(s is None or set(s) == {"width", "height"} for s in column(df, "size"))


@pytest.mark.parametrize("backend", BACKENDS)
def test_optional_override_columns_get_nulls(backend: Backend):
    # Nulls and values together need a few rows and a null rate between none and all
    df = find(
        dataframes(ShapeSchema, backend, overrides=OVERRIDES, min_rows=5),
        lambda df: None in column(df, "size") and len(set(map(str, column(df, "size")))) > 1,
        settings=settings(database=None, max_examples=500),
    )

    assert None in column(df, "size")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", list(OVERRIDES))
def test_columns_the_generator_does_not_make_need_overrides(backend: Backend, name: str):
    overrides = {k: v for k, v in OVERRIDES.items() if k != name}

    with pytest.raises(InvalidArgument, match=rf"'{name}'.*overrides"):
        dataframes(ShapeSchema, backend, overrides=overrides)


class UniqueValueSchema(Protocol):
    value: Annotated[int | str, Unique()]


@pytest.mark.parametrize("backend", BACKENDS)
def test_unique_override_columns_compare_values_by_content(backend: Backend):
    strategy = dataframes(
        UniqueValueSchema,
        backend,
        overrides={"value": st.sampled_from([0, "0", 1])},
        min_rows=1,
    )

    for df in draw_all(strategy):
        value = column(df, "value")
        assert len(value) == len({(type(v), v) for v in value}) <= 3


class UniqueTagsSchema(Protocol):
    tags: Annotated[list[int], Unique()]


def test_validators_pavise_rejects_on_list_columns_are_rejected_on_creation():
    with pytest.raises(InvalidArgument, match=r"'tags'.*Unique cannot be used on a list"):
        dataframes(UniqueTagsSchema, "pandas", overrides={"tags": st.lists(st.integers())})


class KeyedTagsSchema(UniqueKeys[Key[Literal["tags", "flag"]]], Protocol):
    tags: list[int]
    flag: bool


@pytest.mark.parametrize("backend", BACKENDS)
def test_unique_keys_over_override_columns_compare_values_by_content(backend: Backend):
    strategy = dataframes(
        KeyedTagsSchema, backend, overrides={"tags": st.lists(st.integers(0, 1), max_size=1)}
    )

    for df in draw_all(strategy):
        keys = [(tuple(t), f) for t, f in zip(column(df, "tags"), column(df, "flag"))]
        assert len(keys) == len(set(keys))


class CheckedPointSchema(Protocol):
    point: Annotated[Point, Custom(lambda p: p["x"] < p["y"], "x below y")]


@pytest.mark.parametrize("backend", BACKENDS)
def test_override_values_pavise_rejects_are_left_out(backend: Backend):
    strategy = dataframes(
        CheckedPointSchema,
        backend,
        overrides={
            "point": st.fixed_dictionaries({"x": st.integers(0, 9), "y": st.integers(0, 9)})
        },
    )

    for df in draw_all(strategy):
        assert all(p["x"] < p["y"] for p in column(df, "point"))


PandasArrowSchema = make_dataclass("PandasArrowSchema", [("value", pd.ArrowDtype(pa.int16()))])
PolarsListSchema = make_dataclass("PolarsListSchema", [("value", pl.List(pl.Int8))])
PolarsDecimalSchema = make_dataclass("PolarsDecimalSchema", [("value", pl.Decimal(10, 2))])


@pytest.mark.parametrize(
    ("schema", "backend", "strategy", "dtype"),
    [
        (PandasArrowSchema, "pandas", st.integers(-100, 100), pd.ArrowDtype(pa.int16())),
        (PolarsListSchema, "polars", st.lists(st.integers(-100, 100)), pl.List(pl.Int8)),
    ],
)
def test_overrides_give_columns_of_dtypes_the_generator_does_not_make(
    schema: type, backend: Backend, strategy: Any, dtype: Any
):
    for df in draw_all(dataframes(schema, backend, overrides={"value": strategy})):
        assert df["value"].dtype == dtype


def test_dtypes_the_generator_does_not_make_need_overrides():
    with pytest.raises(InvalidArgument, match=r"'value'.*Decimal.*overrides"):
        dataframes(PolarsDecimalSchema, "polars")


class UniqueAnySchema(Protocol):
    value: Annotated[Any, Unique()]


@pytest.mark.parametrize("backend", BACKENDS)
def test_unique_override_columns_treat_equal_values_of_other_types_as_duplicates(backend: Backend):
    # pandas and polars find 1, True and 1.0 duplicates of each other, as Python compares them
    strategy = dataframes(
        UniqueAnySchema,
        backend,
        overrides={"value": st.sampled_from([1, True, 1.0, "a"])},
        min_rows=1,
    )

    for df in draw_all(strategy):
        assert len(column(df, "value")) <= 2


class Opaque:
    def __init__(self, value: int) -> None:
        self.value = value


DecimalSchema = make_dataclass("DecimalSchema", [("value", Decimal)])
OpaqueSchema = make_dataclass("OpaqueSchema", [("value", Opaque)])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("schema", "strategy"),
    [
        (DecimalSchema, st.decimals(0, 9, places=1)),
        (OpaqueSchema, st.builds(Opaque, st.integers())),
    ],
)
def test_types_pavise_does_not_validate_are_rejected_even_with_overrides(
    schema: type, strategy: Any, backend: Backend
):
    with pytest.raises(InvalidArgument, match=r"'value'.*pavise does not validate"):
        dataframes(schema, backend, overrides={"value": strategy})


PolarsBareListSchema = make_dataclass("PolarsBareListSchema", [("value", pl.List)])
PandasBareArrowSchema = make_dataclass("PandasBareArrowSchema", [("value", pd.ArrowDtype)])


@pytest.mark.parametrize(
    ("schema", "backend"),
    [(PolarsBareListSchema, "polars"), (PandasBareArrowSchema, "pandas")],
)
def test_dtype_classes_that_need_arguments_point_at_an_instance(schema: type, backend: Backend):
    with pytest.raises(InvalidArgument, match=r"'value'.*instance"):
        dataframes(schema, backend, overrides={"value": st.integers()})


class SizesSchema(Protocol):
    sizes: list[Size]


@pytest.mark.parametrize("backend", BACKENDS)
def test_dataclasses_within_lists_become_dicts(backend: Backend):
    strategy = dataframes(
        SizesSchema,
        backend,
        overrides={"sizes": st.lists(st.builds(Size, st.integers(0, 9), st.integers(0, 9)))},
        min_rows=1,
    )

    for df in draw_all(strategy):
        assert all(set(s) == {"width", "height"} for sizes in column(df, "sizes") for s in sizes)
