"""Columns with Custom validators: rows the function rejects are generated again."""

from datetime import datetime
from typing import Annotated, Any, Literal, Protocol

import pandas as pd
import polars as pl
import pytest
from hypothesis import find, settings
from hypothesis.errors import InvalidArgument, NoSuchExample

from pavise._strategies.strategy import Backend, dataframes, generate
from pavise.validators import Custom, In, Range, Unique

BACKENDS: list[Backend] = ["pandas", "polars"]


def column(df: Any, name: str) -> list[Any]:
    """A column's values as Python objects, with nulls as None."""
    if isinstance(df, pl.DataFrame):
        return df[name].to_list()
    return [None if pd.isna(v) else v for v in df[name].tolist()]


def is_even(value: Any) -> bool:
    return value % 2 == 0


def is_null_or_even(value: Any) -> bool:
    # pandas passes nulls to Custom, as pd.NA: https://github.com/kitagry/pavise/issues/145
    return bool(pd.isna(value)) or value % 2 == 0


class CustomSchema(Protocol):
    even: Annotated[int, Custom(is_even, "must be even")]
    # The backend passes its own value type: pandas a Timestamp, polars a datetime
    weekday: Annotated[datetime, Custom(lambda d: d.weekday() < 5, "must be a weekday")]
    word: Annotated[str, Custom(lambda s: s.isascii(), "must be ASCII")]
    maybe_even: Annotated[int | None, Custom(is_null_or_even, "must be even")]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("edges", [False, True])
def test_rows_a_custom_function_rejects_are_generated_again(
    backend: Backend, seed: int, edges: bool
):
    # Validation raises if any row is still rejected
    df = generate(CustomSchema, backend, rows=2_000, seed=seed, null_rate=0.5, edges=edges)

    assert len(df) == 2_000


@pytest.mark.parametrize("backend", BACKENDS)
def test_fewer_rows_keep_the_leading_rows_with_custom(backend: Backend):
    many = generate(CustomSchema, backend, rows=50, seed=3, edges=True)
    few = generate(CustomSchema, backend, rows=20, seed=3, edges=True)

    assert column(many, "even")[:20] == column(few, "even")
    assert column(many, "word")[:20] == column(few, "word")


class RareSchema(Protocol):
    value: Annotated[int, Custom(lambda v: False, "is never valid")]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_custom_function_rejecting_nearly_everything_suggests_overrides(backend: Backend):
    with pytest.raises(InvalidArgument, match=r"'value'.*is never valid.*overrides"):
        generate(RareSchema, backend, rows=10, seed=0)


class EvenSlotSchema(Protocol):
    slot: Annotated[int, Unique(), Range(1, 10), Custom(is_even, "must be even")]


@pytest.mark.parametrize(
    "backend",
    [
        "pandas",
        pytest.param(
            "polars",
            marks=pytest.mark.xfail(
                reason="polars fails on Custom over an empty column: "
                "https://github.com/kitagry/pavise/issues/148",
                strict=True,
            ),
        ),
    ],
)
def test_unique_columns_count_only_the_values_custom_accepts(backend: Backend):
    strategy = dataframes(EvenSlotSchema, backend, max_rows=100)
    quick = settings(database=None, max_examples=200)

    assert len(find(strategy, lambda df: len(df) >= 5, settings=quick)) == 5
    with pytest.raises(NoSuchExample):
        find(strategy, lambda df: len(df) > 5, settings=quick)
    with pytest.raises(InvalidArgument, match=r"'slot'.*5 distinct"):
        dataframes(EvenSlotSchema, backend, min_rows=6)


class CustomChoiceSchema(Protocol):
    size: Annotated[Literal[1, 2, 3, 4], Custom(is_even, "must be even")]
    status: Annotated[str, In(["a", "bb", "ccc"]), Custom(lambda s: len(s) > 1, "long")]


@pytest.mark.parametrize("backend", BACKENDS)
def test_custom_narrows_literal_and_in_choices(backend: Backend):
    df = generate(CustomChoiceSchema, backend, rows=500, seed=0)

    assert set(column(df, "size")) == {2, 4}
    assert set(column(df, "status")) == {"bb", "ccc"}
