"""Columns whose values come from a pool drawn from hypothesis: overrides and Regex."""

import re
from typing import Annotated, Any, Protocol

import pandas as pd
import polars as pl
import pytest
from hypothesis import HealthCheck, find, given, settings
from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument, NoSuchExample

from pavise._strategies.strategy import Backend, dataframes
from pavise.validators import Custom, MaxLen, MinLen, Range, Regex, Unique

from ._examples import first_example

BACKENDS: list[Backend] = ["pandas", "polars"]
QUICK = settings(max_examples=30, database=None, deadline=None)


def column(df: Any, name: str) -> list[Any]:
    """A column's values as Python objects, with nulls as None."""
    if isinstance(df, pl.DataFrame):
        return df[name].to_list()
    return [None if pd.isna(v) else v for v in df[name].tolist()]


def draw_all(strategy: Any, examples: int = 30) -> list[Any]:
    drawn: list[Any] = []

    @QUICK
    @given(strategy)
    def collect(df: Any) -> None:
        drawn.append(df)

    collect()
    return drawn[:examples]


def counted(values: st.SearchStrategy[Any], draws: list[Any]) -> st.SearchStrategy[Any]:
    """``values``, with every value drawn appended to ``draws``."""

    def record(value: Any) -> Any:
        draws.append(value)
        return value

    return values.map(record)


def per_example(frames: st.SearchStrategy[Any], draws: list[Any]) -> st.SearchStrategy[Any]:
    """``frames``, with ``draws`` holding only the values drawn for the current example."""

    @st.composite
    def strategy(draw: st.DrawFn) -> Any:
        draws.clear()
        return draw(frames)

    return strategy()


class ContactSchema(Protocol):
    email: str
    age: Annotated[int, Range(0, 150)]
    nickname: Annotated[str | None, MaxLen(5)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_override_supplies_the_values_of_its_column(backend: Backend):
    emails = ["alice@example.com", "bob@example.org"]
    strategy = dataframes(ContactSchema, backend, overrides={"email": st.sampled_from(emails)})

    for df in draw_all(strategy):
        assert set(column(df, "email")) <= set(emails)


@pytest.mark.parametrize("backend", BACKENDS)
def test_override_values_that_break_a_validator_are_left_out(backend: Backend):
    strategy = dataframes(
        ContactSchema,
        backend,
        overrides={"age": st.integers(-50, 200), "nickname": st.text(max_size=10)},
    )

    for df in draw_all(strategy):
        assert all(0 <= age <= 150 for age in column(df, "age"))
        assert all(n is None or len(n) <= 5 for n in column(df, "nickname"))


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_optional_column_with_an_override_still_gets_nulls(backend: Backend):
    df = find(
        dataframes(ContactSchema, backend, overrides={"nickname": st.just("kit")}),
        lambda df: None in column(df, "nickname") and "kit" in column(df, "nickname"),
        settings=settings(database=None),
    )

    assert set(column(df, "nickname")) == {"kit", None}


@pytest.mark.parametrize("backend", BACKENDS)
def test_override_values_shrink(backend: Backend):
    df = find(
        dataframes(ContactSchema, backend, overrides={"email": st.text(min_size=1)}),
        lambda df: len(df) >= 3,
        settings=settings(database=None),
    )

    assert column(df, "email") == ["0", "0", "0"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_override_of_the_wrong_type_is_rejected_when_drawn(backend: Backend):
    strategy = dataframes(ContactSchema, backend, overrides={"age": st.just(1.5)}, min_rows=1)

    with pytest.raises(InvalidArgument, match=r"'age'.*1\.5.*int"):
        first_example(strategy)


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_override_whose_values_a_validator_always_rejects_names_both(backend: Backend):
    strategy = dataframes(
        ContactSchema, backend, overrides={"age": st.integers(1000, 2000)}, min_rows=1
    )

    with pytest.raises(InvalidArgument, match=r"'age'.*override.*Range"):
        first_example(strategy)


class RareCodeSchema(Protocol):
    code: Annotated[int, Custom(lambda v: v % 20 == 0, "must be a multiple of 20")]


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_override_once_accepted_is_not_blamed_for_an_unlucky_example(backend: Backend):
    # About 1 in 20 values pass, so some examples draw 20 distinct values that all fail
    strategy = dataframes(
        RareCodeSchema,
        backend,
        overrides={"code": st.integers(1, 10**6)},
        # polars fails on Custom over an empty column: https://github.com/kitagry/pavise/issues/148
        min_rows=1,
    )

    @settings(
        max_examples=300,
        database=None,
        deadline=None,
        derandomize=True,
        suppress_health_check=[HealthCheck.filter_too_much, HealthCheck.too_slow],
    )
    @given(strategy)
    def accepted(df: Any) -> None:
        assert all(v % 20 == 0 for v in column(df, "code"))

    accepted()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"unknown": st.just(1)}, r"'unknown'.*not a column"),
        ({"email": "alice@example.com"}, r"'email'.*SearchStrategy"),
    ],
)
def test_invalid_overrides_are_rejected_on_creation(overrides: dict[str, Any], message: str):
    with pytest.raises(InvalidArgument, match=message):
        dataframes(ContactSchema, "pandas", overrides=overrides)


class TagsSchema(Protocol):
    tags: list[str]


def test_an_override_cannot_stand_in_for_an_unsupported_type():
    with pytest.raises(InvalidArgument, match=r"'tags'.*list\[str\].*overrides"):
        dataframes(TagsSchema, "pandas", overrides={"tags": st.lists(st.text())})


class CodeSchema(Protocol):
    code: Annotated[str, Regex(r"[A-Z]{2}-\d{4}")]
    short: Annotated[str | None, Regex(r"[a-z]+"), MaxLen(3)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_regex_columns_match_their_pattern(backend: Backend):
    for df in draw_all(dataframes(CodeSchema, backend)):
        assert all(re.fullmatch(r"[A-Z]{2}-\d{4}", v) for v in column(df, "code"))
        assert all(v is None or re.fullmatch(r"[a-z]{1,3}", v) for v in column(df, "short"))


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_override_takes_the_place_of_a_regex_and_is_checked_against_it(backend: Backend):
    strategy = dataframes(
        CodeSchema, backend, overrides={"code": st.sampled_from(["AB-1234", "nope", "CD-0000"])}
    )

    for df in draw_all(strategy):
        assert set(column(df, "code")) <= {"AB-1234", "CD-0000"}


class RegexOnIntSchema(Protocol):
    value: Annotated[int, Regex(r"\d+")]


def test_regex_on_a_column_that_is_no_str_is_rejected_on_creation():
    with pytest.raises(InvalidArgument, match=r"'value'.*Regex.*int"):
        dataframes(RegexOnIntSchema, "pandas")


class UniqueCodeSchema(Protocol):
    code: Annotated[str, Regex(r"[A-Z]{3}\d{3}"), Unique()]


@pytest.mark.parametrize("backend", BACKENDS)
def test_unique_pooled_columns_hold_100_rows_at_most(backend: Backend):
    full = dataframes(UniqueCodeSchema, backend, min_rows=100, max_rows=1_000)

    # 100 distinct values in every example make even the smallest one large
    @settings(QUICK, suppress_health_check=[HealthCheck.large_base_example])
    @given(full)
    def has_100_rows(df: Any) -> None:
        assert len(df) == 100

    has_100_rows()
    with pytest.raises(NoSuchExample):
        find(
            dataframes(UniqueCodeSchema, backend, max_rows=1_000),
            lambda df: len(df) > 100,
            settings=QUICK,
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_min_rows_above_what_a_unique_pooled_column_holds_is_rejected(backend: Backend):
    with pytest.raises(InvalidArgument, match=r"'code'.*100"):
        dataframes(UniqueCodeSchema, backend, min_rows=101)


class LongCodeSchema(Protocol):
    code: Annotated[str, Regex(r"[a-z]+"), MinLen(3)]
    name: Annotated[str, MinLen(1)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_pool_whose_simplest_value_is_rejected_still_gives_values(backend: Backend):
    # hypothesis tries the simplest example first, which draws "a" and "" every time
    strategy = dataframes(LongCodeSchema, backend, overrides={"name": st.text()}, min_rows=1)

    df = first_example(strategy)

    assert all(len(v) >= 3 for v in column(df, "code"))
    assert all(len(v) >= 1 for v in column(df, "name"))


class BadRegexSchema(Protocol):
    code: Annotated[str, Regex(r"[")]


def test_a_regex_python_cannot_compile_is_rejected_on_creation():
    with pytest.raises(InvalidArgument, match=r"'code'.*Regex.*overrides"):
        dataframes(BadRegexSchema, "pandas")


class EmptyRangeSchema(Protocol):
    age: Annotated[int, Range(10, 0)]


def test_an_override_does_not_blame_the_type_for_an_empty_range():
    with pytest.raises(InvalidArgument, match=r"'age': no value satisfies") as info:
        dataframes(EmptyRangeSchema, "pandas", overrides={"age": st.integers()})

    assert "even with overrides" not in str(info.value)


class UniqueLetterSchema(Protocol):
    picked: Annotated[str, Unique()]
    letter: Annotated[str, Regex(r"[ab]"), Unique()]


@pytest.mark.parametrize("backend", BACKENDS)
def test_unique_pooled_columns_hold_as_many_rows_as_their_strategy_has_values(
    backend: Backend,
):
    strategy = dataframes(
        UniqueLetterSchema, backend, overrides={"picked": st.sampled_from(["x", "y", "z"])}
    )

    assert len(find(strategy, lambda df: len(df) >= 2, settings=QUICK)) == 2
    for df in draw_all(strategy):
        assert len(df) <= 2
        assert set(column(df, "picked")) <= {"x", "y", "z"}


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_unique_pooled_column_stops_drawing_once_its_strategy_runs_out_of_values(
    backend: Backend,
):
    draws: list[Any] = []
    picked = counted(st.sampled_from(["x", "y", "z"]), draws)
    strategy = per_example(
        dataframes(UniqueLetterSchema, backend, overrides={"picked": picked}), draws
    )

    # Rows are drawn up to 1,000, yet the strategy has 3 values: drawing as many values as rows
    # makes every example large for hypothesis to replay and shrink
    @settings(QUICK)
    @given(strategy)
    def draws_few(df: Any) -> None:
        assert len(draws) <= 20

    draws_few()


class UniqueNumberSchema(Protocol):
    picked: Annotated[int, Unique()]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_unique_pooled_column_fills_min_rows_close_to_the_values_of_its_strategy(
    backend: Backend,
):
    # Drawing 50 of 60 values brings repeated ones in a row by chance, long before the
    # strategy runs out of values
    strategy = dataframes(
        UniqueNumberSchema, backend, overrides={"picked": st.integers(0, 59)}, min_rows=50
    )

    for df in draw_all(strategy):
        assert len(df) >= 50
