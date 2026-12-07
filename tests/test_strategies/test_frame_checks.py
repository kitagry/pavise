"""DataFrame-level constraints: NotRequiredColumn, unique keys and DataFrame checks."""

import warnings
from typing import Annotated, Any, Literal, Protocol

import numpy as np
import pandas as pd
import polars as pl
import pytest
from hypothesis import find, given, settings
from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument, NoSuchExample

from pavise._strategies.frame import ColumnSettings, build_frame
from pavise._strategies.plan import plan_frame
from pavise._strategies.strategy import Backend, dataframes, generate
from pavise.checks import Check, Checked, Key, UniqueKeys, dataframe_check, unique
from pavise.types import NotRequiredColumn
from pavise.validators import Custom, Range, Regex, Unique

BACKENDS: list[Backend] = ["pandas", "polars"]
QUICK = settings(max_examples=30, database=None, deadline=None)


def column(df: Any, name: str) -> list[Any]:
    """A column's values as Python objects, with nulls as None."""
    if isinstance(df, pl.DataFrame):
        return df[name].to_list()
    return [None if pd.isna(v) else v for v in df[name].tolist()]


def keys(df: Any, names: list[str]) -> list[tuple[Any, ...]]:
    return list(zip(*(column(df, name) for name in names)))


class ProfileSchema(Protocol):
    user_id: int
    age: NotRequiredColumn[Annotated[int, Range(0, 150)]]
    nickname: NotRequiredColumn[str | None]


@pytest.mark.parametrize("backend", BACKENDS)
def test_columns_that_may_be_missing_are_sometimes_left_out(backend: Backend):
    strategy = dataframes(ProfileSchema, backend)

    without = find(strategy, lambda df: "age" not in df.columns, settings=QUICK)
    with_age = find(strategy, lambda df: "age" in df.columns, settings=QUICK)

    assert "user_id" in without.columns
    assert all(0 <= v <= 150 for v in column(with_age, "age"))


@pytest.mark.parametrize("backend", BACKENDS)
def test_columns_that_may_be_missing_shrink_to_present(backend: Backend):
    df = find(dataframes(ProfileSchema, backend), lambda df: True, settings=QUICK)

    assert list(df.columns) == ["user_id", "age", "nickname"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_leaving_a_column_out_keeps_the_other_columns(backend: Backend):
    full = generate(ProfileSchema, backend, rows=50, seed=1)
    partial = generate(ProfileSchema, backend, rows=50, seed=1, absent={"age"})

    assert list(partial.columns) == ["user_id", "nickname"]
    assert column(full, "user_id") == column(partial, "user_id")
    assert column(full, "nickname") == column(partial, "nickname")


class MaybeSchema(Protocol):
    a: NotRequiredColumn[int]
    b: NotRequiredColumn[str]


def test_a_polars_dataframe_with_rows_keeps_a_column():
    @QUICK
    @given(dataframes(MaybeSchema, "polars", min_rows=1))
    def has_a_column(df: Any) -> None:
        assert len(df.columns) >= 1
        assert len(df) >= 1

    has_a_column()


class GridSchema(UniqueKeys[Key[Literal["x", "y"]]], Protocol):
    x: Annotated[int, Range(0, 9)]
    y: Annotated[int, Range(0, 9)]
    label: str


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("rows", [0, 10, 90, 100])
def test_unique_keys_hold_no_duplicate_combination(backend: Backend, rows: int):
    df = generate(GridSchema, backend, rows=rows, seed=2)

    assert len(df) == rows
    assert len(set(keys(df, ["x", "y"]))) == rows


@pytest.mark.parametrize("backend", BACKENDS)
def test_unique_keys_limit_the_rows(backend: Backend):
    quick = settings(database=None, max_examples=100)

    with pytest.raises(NoSuchExample):
        find(
            dataframes(GridSchema, backend, max_rows=1_000),
            lambda df: len(df) > 100,
            settings=quick,
        )
    with pytest.raises(InvalidArgument, match=r"\['x', 'y'\].*100 distinct"):
        dataframes(GridSchema, backend, min_rows=101)


class EventKeySchema(UniqueKeys[Key[Literal["user_id", "day"]]], Protocol):
    user_id: int | None
    day: Annotated[int, Range(1, 31)]
    count: int


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("seed", range(3))
def test_unique_keys_over_many_values_count_nulls_as_equal(backend: Backend, seed: int):
    df = generate(EventKeySchema, backend, rows=2_000, seed=seed, null_rate=0.5)

    assert len(set(keys(df, ["user_id", "day"]))) == 2_000


class CheckedNullKeySchema(UniqueKeys[Key[Literal["day", "slot"]]], Protocol):
    day: Annotated[int | None, Custom(lambda v: v % 2 == 0, "odd")]
    slot: Annotated[int, Range(0, 999)]


class TextNullKeySchema(UniqueKeys[Key[Literal["note", "slot"]]], Protocol):
    note: str | None
    slot: Annotated[int, Range(0, 999)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("schema", [CheckedNullKeySchema, TextNullKeySchema])
def test_unique_keys_with_a_column_of_only_nulls_fill_every_combination(
    backend: Backend, schema: type
):
    # With nulls only, the key has the 1,000 combinations of the other column, whatever the
    # checks or the strings of the null column
    df = generate(schema, backend, rows=1_000, seed=0, null_rate=1.0)

    assert len(set(keys(df, list(schema.__annotations__)))) == 1_000


class LowSlot(Check):
    def __call__(self, df: Any) -> Any:
        if isinstance(df, pl.DataFrame):
            return pl.col("slot") < 500
        return df["slot"] < 500


class CheckedNullKeyLowSlotSchema(CheckedNullKeySchema, Checked[LowSlot], Protocol):
    pass


class TextNullKeyLowSlotSchema(TextNullKeySchema, Checked[LowSlot], Protocol):
    pass


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("schema", [CheckedNullKeyLowSlotSchema, TextNullKeyLowSlotSchema])
def test_rows_a_check_rejects_are_generated_again_in_a_key_with_only_nulls(
    backend: Backend, schema: type
):
    df = generate(schema, backend, rows=100, seed=0, null_rate=1.0)

    assert all(slot < 500 for slot in column(df, "slot"))
    assert len(set(column(df, "slot"))) == 100


class PositiveAmount(Check):
    def __call__(self, df: Any) -> Any:
        if isinstance(df, pl.DataFrame):
            return pl.col("amount") > 0
        return df["amount"] > 0


class FullNullKeySchema(UniqueKeys[Key[Literal["day", "slot"]]], Checked[PositiveAmount], Protocol):
    day: Annotated[int | None, Range(0, 9)]
    slot: Annotated[int, Range(0, 999)]
    amount: int


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_full_key_few_with_values_too_stays_fixed_when_a_column_has_only_nulls(
    backend: Backend,
):
    # The key has few combinations with values in day as well, so a check on another column
    # leaves it as enumerated: drawing slot again at random would hardly fill every combination
    df = generate(FullNullKeySchema, backend, rows=1_000, seed=0, null_rate=1.0)

    assert len(set(column(df, "slot"))) == 1_000
    assert all(amount > 0 for amount in column(df, "amount"))


@pytest.mark.parametrize("backend", BACKENDS)
def test_fewer_rows_keep_the_leading_rows_with_unique_keys(backend: Backend):
    many = generate(EventKeySchema, backend, rows=500, seed=3)
    few = generate(EventKeySchema, backend, rows=200, seed=3)

    assert keys(many, ["user_id", "day"])[:200] == keys(few, ["user_id", "day"])


with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)

    @unique("x", "y")
    class DecoratedGridSchema(Protocol):
        x: Annotated[int, Range(0, 9)]
        y: bool


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_unique_decorator_is_a_unique_key(backend: Backend):
    df = generate(DecoratedGridSchema, backend, rows=20, seed=0)

    assert len(set(keys(df, ["x", "y"]))) == 20
    with pytest.raises(InvalidArgument, match="20 distinct"):
        dataframes(DecoratedGridSchema, backend, min_rows=21)


class SingleKeySchema(UniqueKeys[Key[Literal["code"]]], Protocol):
    code: Annotated[int, Range(0, 9)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_key_of_one_column_is_unique(backend: Backend):
    df = generate(SingleKeySchema, backend, rows=10, seed=0)

    assert sorted(column(df, "code")) == list(range(10))
    with pytest.raises(InvalidArgument, match=r"'code'.*10 distinct"):
        dataframes(SingleKeySchema, backend, min_rows=11)


@dataframe_check(lambda df: df["start"] < df["end"], name="start_before_end")
class IntervalSchema(Protocol):
    start: Annotated[int, Range(0, 100)]
    end: Annotated[int, Range(0, 100)]


class EndAfterStart(Check):
    def __call__(self, df: Any) -> Any:
        if isinstance(df, pl.DataFrame):
            return pl.col("end") > pl.col("start")
        return df["end"] > df["start"]


class CheckedIntervalSchema(Checked[EndAfterStart], Protocol):
    start: Annotated[int, Range(0, 100)]
    end: Annotated[int, Range(0, 100)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("schema", [IntervalSchema, CheckedIntervalSchema])
@pytest.mark.parametrize("seed", range(3))
def test_rows_a_dataframe_check_rejects_are_generated_again(
    backend: Backend, schema: type, seed: int
):
    df = generate(schema, backend, rows=2_000, seed=seed, edges=True)

    assert all(s < e for s, e in keys(df, ["start", "end"]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_fewer_rows_keep_the_leading_rows_with_a_row_check(backend: Backend):
    many = generate(IntervalSchema, backend, rows=300, seed=4)
    few = generate(IntervalSchema, backend, rows=100, seed=4)

    assert keys(many, ["start", "end"])[:100] == keys(few, ["start", "end"])


@dataframe_check(lambda df: bool(df["a"].sum() >= 0), name="sum_not_negative")
class SumSchema(Protocol):
    a: Annotated[int, Range(-10, 10)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("seed", range(10))
def test_a_check_returning_one_bool_regenerates_the_dataframe(backend: Backend, seed: int):
    df = generate(SumSchema, backend, rows=5, seed=seed)

    assert sum(column(df, "a")) >= 0


@dataframe_check(lambda df: False, name="never")
class NeverSchema(Protocol):
    a: int


@dataframe_check(lambda df: df["a"] != df["a"], name="never_per_row")
class NeverPerRowSchema(Protocol):
    a: int


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("schema", "message"),
    [(NeverSchema, r"'never'.*Series"), (NeverPerRowSchema, r"'never_per_row'.*overrides")],
)
def test_a_check_rejecting_every_dataframe_is_reported(
    backend: Backend, schema: type, message: str
):
    with pytest.raises(InvalidArgument, match=message):
        generate(schema, backend, rows=10, seed=0)


@dataframe_check(lambda df: df["id"] % 2 == 0, name="even_id")
class EvenIdSchema(Protocol):
    id: Annotated[int, Unique(), Range(0, 1_000)]
    other: int


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_check_on_unique_columns_names_them(backend: Backend):
    with pytest.raises(InvalidArgument, match=r"'even_id'.*Unique.*'id'"):
        generate(EvenIdSchema, backend, rows=50, seed=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_dataframes_satisfy_their_checks(backend: Backend):
    @QUICK
    @given(dataframes(IntervalSchema, backend))
    def checked(df: Any) -> None:
        assert all(s < e for s, e in keys(df, ["start", "end"]))

    checked()


class OverlappingKeysSchema(UniqueKeys[Key[Literal["a", "b"]] | Key[Literal["b", "c"]]], Protocol):
    a: Annotated[int, Range(0, 9)]
    b: Annotated[int, Range(0, 9)]
    c: Annotated[int, Range(0, 9)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_keys_sharing_a_column_are_both_unique(backend: Backend):
    df = generate(OverlappingKeysSchema, backend, rows=90, seed=0)

    assert len(set(keys(df, ["a", "b"]))) == 90
    assert len(set(keys(df, ["b", "c"]))) == 90


class NullableKeySchema(UniqueKeys[Key[Literal["a", "b"]]], Protocol):
    a: bool | None
    b: Annotated[int, Range(0, 9)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("null_rate", "combinations"), [(0.0, 20), (1.0, 10)])
def test_a_key_holds_fewer_rows_without_a_choice_of_null(
    backend: Backend, null_rate: float, combinations: int
):
    df = generate(NullableKeySchema, backend, rows=combinations, seed=0, null_rate=null_rate)

    assert len(set(keys(df, ["a", "b"]))) == combinations
    with pytest.raises(InvalidArgument, match=f"only {combinations} distinct"):
        generate(NullableKeySchema, backend, rows=combinations + 1, seed=0, null_rate=null_rate)


@dataframe_check(lambda df: pl.col("a").sum() >= 0, name="sum_not_negative")
class PolarsSumSchema(Protocol):
    a: Annotated[int, Range(-10, 10)]


@pytest.mark.parametrize("seed", range(10))
def test_a_polars_expression_of_one_value_regenerates_the_dataframe(seed: int):
    df = generate(PolarsSumSchema, "polars", rows=5, seed=seed)

    assert sum(column(df, "a")) >= 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_only_columns_that_may_be_missing_can_be_left_out(backend: Backend):
    with pytest.raises(InvalidArgument, match=r"\['user_id'\]"):
        generate(ProfileSchema, backend, rows=5, seed=0, absent={"user_id"})


class TrueKeySchema(UniqueKeys[Key[Literal["flag", "slot"]]], Protocol):
    flag: Annotated[bool, Custom(lambda v: bool(v), "must be true")]
    slot: Annotated[int, Range(0, 2)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_unique_keys_count_only_the_values_custom_accepts(backend: Backend):
    df = generate(TrueKeySchema, backend, rows=3, seed=0)

    assert sorted(keys(df, ["flag", "slot"])) == [(True, 0), (True, 1), (True, 2)]
    with pytest.raises(InvalidArgument, match=r"\['flag', 'slot'\].*3 distinct"):
        dataframes(TrueKeySchema, backend, min_rows=4)


class OverriddenKeySchema(UniqueKeys[Key[Literal["code", "flag"]]], Protocol):
    code: int
    flag: bool


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_key_over_a_pool_fills_every_combination(backend: Backend):
    @settings(max_examples=200, database=None, deadline=None)
    @given(dataframes(OverriddenKeySchema, backend, overrides={"code": st.integers(0, 31)}))
    def unique_keys(df: Any) -> None:
        assert len(set(keys(df, ["code", "flag"]))) == len(df)

    unique_keys()


class ThreeNullableKeySchema(UniqueKeys[Key[Literal["a", "b", "c"]]], Protocol):
    a: bool | None
    b: bool | None
    c: bool | None


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_key_needing_nulls_for_min_rows_rarely_rejects(backend: Backend):
    @QUICK
    @given(dataframes(ThreeNullableKeySchema, backend, min_rows=20))
    def enough_rows(df: Any) -> None:
        assert len(df) >= 20

    enough_rows()


class OptionalKeySchema(UniqueKeys[Key[Literal["a", "b"]]], Protocol):
    a: NotRequiredColumn[bool]
    b: bool
    c: int


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_key_with_a_column_left_out_does_not_limit_rows(backend: Backend):
    df = generate(OptionalKeySchema, backend, rows=10, seed=0, absent={"a"})

    assert len(df) == 10


class PooledKeySchema(UniqueKeys[Key[Literal["n", "code"]]], Protocol):
    n: int
    code: Annotated[str, Regex(r"[a-z]{0,8}")]


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_key_with_a_column_of_many_values_and_an_empty_pool_is_empty(backend: Backend):
    df = find(dataframes(PooledKeySchema, backend), lambda df: len(df) == 0, settings=QUICK)

    assert len(df) == 0


class NullKeySchema(UniqueKeys[Key[Literal["zero", "maybe"]]], Protocol):
    zero: Literal[0]
    maybe: int | None


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_key_with_an_all_null_column_of_many_values_holds_one_row(backend: Backend):
    df = generate(NullKeySchema, backend, rows=1, seed=0, null_rate=1.0)

    assert keys(df, ["zero", "maybe"]) == [(0, None)]


@dataframe_check(lambda df: df["code"] >= 0, name="non_negative")
class CheckedPooledKeySchema(UniqueKeys[Key[Literal["code", "flag"]]], Protocol):
    code: int
    flag: bool


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_check_draws_a_key_over_a_pool_again(backend: Backend):
    frame = plan_frame(CheckedPooledKeySchema, {"code": st.integers()})
    column_settings = {
        "code": ColumnSettings(0.0, False, np.array([-2, -1, 0, 1, 2])),
        "flag": ColumnSettings(0.0, False),
    }

    df = build_frame(frame, backend, rows=6, seed=0, settings=column_settings)

    assert (df["code"] >= 0).all()
    assert len(set(keys(df, ["code", "flag"]))) == 6


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_key_over_a_pool_holds_the_largest_pool_at_most(backend: Backend):
    with pytest.raises(InvalidArgument, match=r"\['code', 'flag'\].*64 distinct.*pool"):
        dataframes(OverriddenKeySchema, backend, min_rows=65, overrides={"code": st.integers()})
