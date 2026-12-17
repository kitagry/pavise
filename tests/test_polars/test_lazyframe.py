"""Tests for LazyFrame[Schema] support."""

import asyncio
import copy
import importlib.util
import inspect
import re
import threading
import time
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal, Protocol

import pytest

pytest.importorskip("polars")

import polars as pl
from polars.testing import assert_frame_equal

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, InProcessQuery, LazyFrame
from pavise.validators import Ge, Range


class SimpleSchema(Protocol):
    a: int


class MultiColumnSchema(Protocol):
    user_id: int
    name: str
    age: int | None


class LiteralSchema(Protocol):
    status: Literal["pending", "approved", "rejected"]
    priority: Literal[1, 2, 3]


class TestLazyFrameBasic:
    """Basic tests for LazyFrame[Schema]"""

    def test_lazyframe_class_getitem_returns_class(self):
        """LazyFrame[Schema] returns a class"""
        typed = LazyFrame[SimpleSchema]
        assert isinstance(typed, type)

    def test_lazyframe_with_schema_validates_correct_lazyframe(self):
        """LazyFrame[Schema](lf) passes validation for correct schema"""
        lf = pl.LazyFrame({"a": [1, 2, 3]})
        result = LazyFrame[SimpleSchema](lf)
        assert isinstance(result, pl.LazyFrame)

    def test_lazyframe_with_schema_raises_on_missing_column(self):
        """LazyFrame[Schema](lf) raises error for missing column"""
        lf = pl.LazyFrame({"b": [1, 2, 3]})
        with pytest.raises(ValidationError, match="Column 'a': missing"):
            LazyFrame[SimpleSchema](lf)

    def test_lazyframe_with_schema_raises_on_wrong_type(self):
        """LazyFrame[Schema](lf) raises error for wrong column type"""
        lf = pl.LazyFrame({"a": ["x", "y", "z"]})
        with pytest.raises(ValidationError, match="Column 'a': expected int"):
            LazyFrame[SimpleSchema](lf)


class TestLazyFrameCollect:
    """Tests for LazyFrame.collect()"""

    def test_collect_returns_typed_dataframe(self):
        """collect() returns DataFrame[Schema]"""
        lf = pl.LazyFrame({"a": [1, 2, 3]})
        typed_lf = LazyFrame[SimpleSchema](lf)
        result = typed_lf.collect()

        assert isinstance(result, DataFrame)
        assert isinstance(result, pl.DataFrame)
        assert result["a"].to_list() == [1, 2, 3]

    def test_collect_validates_literal_values(self):
        """LazyFrame passes schema check but collect() fails on invalid Literal values"""
        # LazyFrame accepts this because str type matches Literal[str, ...]
        lf = pl.LazyFrame(
            {
                "status": ["pending", "invalid_value"],  # "invalid_value" is not in Literal
                "priority": [1, 2],
            }
        )
        typed_lf = LazyFrame[LiteralSchema](lf)  # Schema-level OK (str type)

        # But collect() fails because value validation happens
        with pytest.raises(ValidationError, match="status"):
            typed_lf.collect()


def _supports_streaming_engine() -> bool:
    # polars 1.0 ignores unknown keyword arguments of collect(), so it would accept engine too
    if "engine" not in inspect.signature(pl.LazyFrame.collect).parameters:
        return False
    try:
        pl.LazyFrame({"a": [1]}).collect(engine="streaming")
    except (TypeError, ValueError):
        return False
    return True


# polars < 1.25 has no streaming engine, and polars < 1.30 has no QueryOptFlags
requires_streaming_engine = pytest.mark.skipif(
    not _supports_streaming_engine(), reason="this polars has no streaming engine"
)
requires_query_opt_flags = pytest.mark.skipif(
    not hasattr(pl, "QueryOptFlags"), reason="this polars has no QueryOptFlags"
)


class TestLazyFrameCollectArguments:
    """collect() passes the arguments of pl.LazyFrame.collect to polars"""

    @requires_streaming_engine
    def test_collect_with_engine_returns_typed_dataframe(self):
        lf = LazyFrame[SimpleSchema](pl.LazyFrame({"a": [1, 2]}))

        result = lf.collect(engine="streaming")

        expected: type = DataFrame[SimpleSchema]
        assert isinstance(result, expected)
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))

    @requires_streaming_engine
    def test_collect_with_engine_validates_values(self):
        lf = LazyFrame[LiteralSchema](pl.LazyFrame({"status": ["invalid_value"], "priority": [1]}))

        with pytest.raises(ValidationError, match="status"):
            lf.collect(engine="streaming")

    @requires_streaming_engine
    def test_unparameterized_collect_with_engine_returns_dataframe(self):
        result = LazyFrame(pl.LazyFrame({"a": [1, 2]})).collect(engine="streaming")

        assert type(result) is DataFrame
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))

    @requires_streaming_engine
    @pytest.mark.parametrize("frame_class", [LazyFrame[SimpleSchema], LazyFrame])
    def test_collect_passes_engine_to_polars(self, frame_class: type[LazyFrame[SimpleSchema]]):
        lf = frame_class(pl.LazyFrame({"a": [1]}))

        with pytest.raises(ValueError, match="engine"):
            lf.collect(engine="not-an-engine")

    @requires_query_opt_flags
    @pytest.mark.parametrize("frame_class", [LazyFrame[SimpleSchema], LazyFrame])
    def test_collect_with_optimizations_returns_dataframe(
        self, frame_class: type[LazyFrame[SimpleSchema]]
    ):
        lf = frame_class(pl.LazyFrame({"a": [1, 2]}))

        result = lf.collect(optimizations=pl.QueryOptFlags.none())

        assert isinstance(result, DataFrame)
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))


def _fetch_until_done(query: InProcessQuery[Any]) -> DataFrame[Any]:
    deadline = time.monotonic() + 10
    while (result := query.fetch()) is None:
        assert time.monotonic() < deadline, "the background query did not finish"
        time.sleep(0.01)
    return result


class TestLazyFrameCollectInBackground:
    """collect(background=True) validates the result when it is fetched"""

    def test_fetch_blocking_returns_typed_dataframe(self):
        query = LazyFrame[SimpleSchema](pl.LazyFrame({"a": [1, 2]})).collect(background=True)

        result = query.fetch_blocking()

        expected: type = DataFrame[SimpleSchema]
        assert isinstance(result, expected)
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))

    def test_fetch_blocking_validates_values(self):
        lf = LazyFrame[LiteralSchema](pl.LazyFrame({"status": ["invalid_value"], "priority": [1]}))
        query = lf.collect(background=True)

        with pytest.raises(ValidationError, match="status"):
            query.fetch_blocking()

    def test_fetch_returns_typed_dataframe_when_done(self):
        query = LazyFrame[SimpleSchema](pl.LazyFrame({"a": [1, 2]})).collect(background=True)

        result = _fetch_until_done(query)

        expected: type = DataFrame[SimpleSchema]
        assert isinstance(result, expected)
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))

    def test_fetch_validates_values(self):
        lf = LazyFrame[LiteralSchema](pl.LazyFrame({"status": ["invalid_value"], "priority": [1]}))
        query = lf.collect(background=True)

        with pytest.raises(ValidationError, match="status"):
            _fetch_until_done(query)

    def test_unparameterized_fetch_blocking_returns_dataframe(self):
        query = LazyFrame(pl.LazyFrame({"a": [1, 2]})).collect(background=True)

        result = query.fetch_blocking()

        assert type(result) is DataFrame
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))

    def test_cancel_interrupts_the_query(self):
        cancelled = threading.Event()

        def wait_for_cancel(df: pl.DataFrame) -> pl.DataFrame:
            cancelled.wait(timeout=10)
            return df

        # The query cannot finish before it is cancelled: it waits in its first step, and
        # polars checks for the interruption in the step after it. The step after is needed
        # because polars does not check inside a Python function, so a cancel while it runs
        # alone would let the query finish. A query kept running by its size instead could
        # fail on its size first (#295).
        gated = (
            pl.LazyFrame({"a": [1, 2]}).map_batches(wait_for_cancel).with_columns(pl.col("a") + 1)
        )
        query = LazyFrame[SimpleSchema](gated).collect(background=True)

        try:
            query.cancel()
        finally:
            # Release the query even if cancel() fails, so its thread does not wait out the timeout
            cancelled.set()

        with pytest.raises(pl.exceptions.ComputeError, match="interrupted"):
            query.fetch_blocking()


requires_gevent = pytest.mark.skipif(
    importlib.util.find_spec("gevent") is None, reason="gevent is not installed"
)


class TestLazyFrameCollectAsync:
    """collect_async() validates the result when it is awaited"""

    def test_await_returns_typed_dataframe(self):
        lf = LazyFrame[SimpleSchema](pl.LazyFrame({"a": [1, 2]}))

        result = asyncio.run(_await(lambda: lf.collect_async()))

        expected: type = DataFrame[SimpleSchema]
        assert isinstance(result, expected)
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))

    def test_await_validates_values(self):
        lf = LazyFrame[LiteralSchema](pl.LazyFrame({"status": ["invalid_value"], "priority": [1]}))

        with pytest.raises(ValidationError, match="status"):
            asyncio.run(_await(lambda: lf.collect_async()))

    def test_unparameterized_await_returns_dataframe(self):
        lf = LazyFrame(pl.LazyFrame({"a": [1, 2]}))

        result = asyncio.run(_await(lambda: lf.collect_async()))

        assert type(result) is DataFrame
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))

    @requires_streaming_engine
    def test_await_with_engine_validates_values(self):
        lf = LazyFrame[LiteralSchema](pl.LazyFrame({"status": ["invalid_value"], "priority": [1]}))

        with pytest.raises(ValidationError, match="status"):
            asyncio.run(_await(lambda: lf.collect_async(engine="streaming")))

    @requires_gevent
    def test_gevent_get_returns_typed_dataframe(self):
        lf = LazyFrame[SimpleSchema](pl.LazyFrame({"a": [1, 2]}))

        result = lf.collect_async(gevent=True).get()

        expected: type = DataFrame[SimpleSchema]
        assert isinstance(result, expected)
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))

    @requires_gevent
    def test_gevent_get_validates_values(self):
        lf = LazyFrame[LiteralSchema](pl.LazyFrame({"status": ["invalid_value"], "priority": [1]}))

        with pytest.raises(ValidationError, match="status"):
            lf.collect_async(gevent=True).get()


async def _await(start: Callable[[], Awaitable[DataFrame[Any]]]) -> DataFrame[Any]:
    # polars binds the result to the event loop running when collect_async() is called
    return await start()


def _with_a_node(lf: pl.LazyFrame) -> pl.LazyFrame:
    # polars raises "no data to time" when profiling a query without nodes, and 1.0 drops
    # a filter in an in-memory frame, so sort it
    return lf.sort(pl.first())


requires_profile = pytest.mark.skipif(
    not hasattr(pl.LazyFrame, "profile"), reason="polars 2.0 removed LazyFrame.profile"
)


@requires_profile
class TestLazyFrameProfile:
    """profile() validates the collected DataFrame and leaves the timings as they are"""

    def test_profile_returns_typed_dataframe_and_timings(self):
        lf = LazyFrame[SimpleSchema](_with_a_node(pl.LazyFrame({"a": [1, 2]})))

        result, timings = lf.profile()

        expected: type = DataFrame[SimpleSchema]
        assert isinstance(result, expected)
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))
        assert type(timings) is pl.DataFrame
        assert timings.columns == ["node", "start", "end"]

    def test_profile_validates_values(self):
        lf = LazyFrame[LiteralSchema](
            _with_a_node(pl.LazyFrame({"status": ["invalid_value"], "priority": [1]}))
        )

        with pytest.raises(ValidationError, match="status"):
            lf.profile()

    def test_unparameterized_profile_returns_dataframe(self):
        result, _ = LazyFrame(_with_a_node(pl.LazyFrame({"a": [1, 2]}))).profile()

        assert type(result) is DataFrame
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))


@pytest.mark.skipif(hasattr(pl.LazyFrame, "profile"), reason="this polars has LazyFrame.profile")
def test_no_profile_when_polars_has_none():
    assert not hasattr(LazyFrame[SimpleSchema], "profile")


class TestLazyFrameCopy:
    """Tests for copying a LazyFrame, which polars does without calling __init__"""

    @pytest.mark.parametrize("frame_class", [LazyFrame[SimpleSchema], LazyFrame])
    @pytest.mark.parametrize(
        "copy_frame",
        [
            pytest.param(lambda lf: lf.clone(), id="clone"),
            pytest.param(copy.copy, id="copy"),
            pytest.param(copy.deepcopy, id="deepcopy"),
        ],
    )
    def test_copy_keeps_class_and_data(
        self,
        frame_class: type[LazyFrame[SimpleSchema]],
        copy_frame: Callable[[pl.LazyFrame], pl.LazyFrame],
    ):
        """A copy is an instance of the same class with the same data"""
        lf = frame_class(pl.LazyFrame({"a": [1, 2, 3]}))

        result = copy_frame(lf)

        assert type(result) is frame_class
        assert_frame_equal(result.collect(), pl.DataFrame({"a": [1, 2, 3]}))


class TestLazyFrameQuery:
    """Tests for methods that build a new query, which can change the columns"""

    @pytest.mark.parametrize("frame_class", [LazyFrame[SimpleSchema], LazyFrame])
    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            pytest.param(lambda lf: lf.select("a"), {"a": [1, 2, 3]}, id="select"),
            pytest.param(lambda lf: lf.filter(pl.col("a") > 1), {"a": [2, 3]}, id="filter"),
            pytest.param(
                lambda lf: lf.with_columns(pl.col("a").cast(pl.String)),
                {"a": ["1", "2", "3"]},
                id="with_columns",
            ),
            pytest.param(lambda lf: lf.rename({"a": "b"}), {"b": [1, 2, 3]}, id="rename"),
        ],
    )
    def test_query_returns_plain_lazyframe(
        self,
        frame_class: type[LazyFrame[SimpleSchema]],
        query: Callable[[pl.LazyFrame], pl.LazyFrame],
        expected: dict[str, list[object]],
    ):
        """The result is a plain pl.LazyFrame, which collect() does not validate"""
        lf = frame_class(pl.LazyFrame({"a": [1, 2, 3]}))

        result = query(lf)

        assert type(result) is pl.LazyFrame
        assert_frame_equal(result.collect(), pl.DataFrame(expected))


class TestLazyFrameMakeEmpty:
    """Tests for LazyFrame.make_empty()"""

    def test_make_empty_creates_empty_lazyframe(self):
        """make_empty() creates an empty LazyFrame with correct columns"""
        result = LazyFrame[MultiColumnSchema].make_empty()

        assert isinstance(result, LazyFrame)
        assert isinstance(result, pl.LazyFrame)

        df = result.collect()
        assert len(df) == 0
        assert set(df.columns) == {"user_id", "name", "age"}

    def test_make_empty_has_correct_dtypes(self):
        """make_empty() creates LazyFrame with correct dtypes"""
        result = LazyFrame[MultiColumnSchema].make_empty()
        schema = result.collect_schema()

        assert schema["user_id"] == pl.Int64
        assert schema["name"] == pl.Utf8
        assert schema["age"] == pl.Int64


class TestLazyFrameLiteralType:
    """Tests for Literal type validation at schema level"""

    def test_literal_str_type_raises_on_wrong_base_type(self):
        """Literal[str] should raise error when column has int type"""
        lf = pl.LazyFrame({"status": [1, 2, 3], "priority": [1, 2, 3]})
        with pytest.raises(ValidationError, match="Column 'status': expected str"):
            LazyFrame[LiteralSchema](lf)

    def test_literal_int_type_raises_on_wrong_base_type(self):
        """Literal[int] should raise error when column has str type"""
        lf = pl.LazyFrame({"status": ["pending", "approved"], "priority": ["a", "b"]})
        with pytest.raises(ValidationError, match="Column 'priority': expected int"):
            LazyFrame[LiteralSchema](lf)

    def test_literal_type_passes_with_correct_base_type(self):
        """Literal type passes when base type matches"""
        lf = pl.LazyFrame({"status": ["pending", "approved"], "priority": [1, 2]})
        result = LazyFrame[LiteralSchema](lf)
        assert isinstance(result, pl.LazyFrame)


class MixedLiteral(Protocol):
    a: Literal["x", 0]


@pytest.mark.parametrize(
    "series",
    [
        pl.Series(["x"]),
        pl.Series([0]),
        pl.Series([0], dtype=pl.Int8),
        pl.Series(["x"], dtype=pl.Categorical),
        pl.Series(["x", 0], dtype=pl.Object),
        pl.Series([], dtype=pl.Null),
    ],
    ids=lambda series: str(series.dtype),
)
def test_mixed_literal_accepts_the_dtype_of_any_of_its_values_as_dataframe_does(
    series: pl.Series,
):
    df = pl.DataFrame({"a": series})

    collected = LazyFrame[MixedLiteral](df.lazy()).collect()

    # Object columns compare by identity in assert_frame_equal
    assert collected.to_dict(as_series=False) == DataFrame[MixedLiteral](df).to_dict(
        as_series=False
    )


def test_mixed_literal_rejects_a_dtype_of_none_of_its_values():
    lf = pl.LazyFrame({"a": [date(2026, 1, 1)]})

    with pytest.raises(ValidationError, match=r"^Column 'a': expected str \| int, got Date$"):
        LazyFrame[MixedLiteral](lf)


def test_values_of_a_mixed_literal_are_checked_on_collect():
    lf = LazyFrame[MixedLiteral](pl.LazyFrame({"a": [1]}))

    with pytest.raises(ValidationError, match="expected one of"):
        lf.collect()


@pytest.mark.parametrize(
    "annotation",
    [
        int | complex,
        complex | str | None,
        Annotated[int | complex, Range(0, 10)],
        Annotated[complex, Range(0, 10)],
    ],
)
def test_unsupported_type_is_rejected_on_creation_before_the_validators_as_dataframe_does(
    annotation: Any,
):
    class Schema(Protocol):
        a: annotation  # pyright: ignore[reportInvalidTypeForm]

    # A dtype Range rejects, so that the unsupported type is reported before the validators
    lf = pl.LazyFrame({"a": [[1]]})

    with pytest.raises(ValidationError, match="^Column 'a': unsupported type: <class 'complex'>$"):
        DataFrame[Schema](lf.collect())
    with pytest.raises(ValidationError, match="^Column 'a': unsupported type: <class 'complex'>$"):
        LazyFrame[Schema](lf)


UNION_COLUMNS = {
    "Int64": pl.Series([1]),
    "Int8": pl.Series([1], dtype=pl.Int8),
    "Float64": pl.Series([1.5]),
    "Float32": pl.Series([1.5], dtype=pl.Float32),
    "String": pl.Series(["x"]),
    "Categorical": pl.Series(["x"], dtype=pl.Categorical),
    "Boolean": pl.Series([True]),
    "Date": pl.Series([date(2026, 1, 1)]),
    "Datetime": pl.Series([datetime(2026, 1, 1)]),
    "Duration": pl.Series([timedelta(days=1)]),
    "Null": pl.Series([], dtype=pl.Null),
    "UInt8": pl.Series([1], dtype=pl.UInt8),
    "Enum": pl.Series(["x"], dtype=pl.Enum(["x"])),
    "empty Float64": pl.Series([], dtype=pl.Float64),
    "empty Date": pl.Series([], dtype=pl.Date),
}
UNIONS = [int | str, float | str, int | float, bool | str, date | str, datetime | int]


@pytest.mark.parametrize("dtype", UNION_COLUMNS)
@pytest.mark.parametrize("annotation", UNIONS, ids=str)
def test_union_column_dtype_is_checked_on_creation_as_dataframe_checks_it(
    annotation: Any, dtype: str
):
    """A dtype DataFrame rejects is rejected when the LazyFrame is created, not on collect()"""

    class Schema(Protocol):
        a: annotation  # pyright: ignore[reportInvalidTypeForm]

    df = pl.DataFrame({"a": UNION_COLUMNS[dtype]})
    try:
        DataFrame[Schema](df)
    except ValidationError as error:
        # Without the sample values, which only collect() reads
        first_line = str(error).partition("\n")[0]
        with pytest.raises(ValidationError, match=f"^{re.escape(first_line)}$"):
            LazyFrame[Schema](df.lazy())
    else:
        LazyFrame[Schema](df.lazy())


def test_union_column_of_several_types_passes_in_object_and_is_checked_on_collect():
    lf = LazyFrame[IntOrStr](pl.LazyFrame({"a": pl.Series(["x", 1.5], dtype=pl.Object)}))

    with pytest.raises(ValidationError, match="expected int \\| str"):
        lf.collect()


BOUND_COLUMNS = {
    "Int64": pl.Series([1]),
    "Boolean": pl.Series([True]),
    "String": pl.Series(["x"]),
    "List": pl.Series([[1]]),
    "Null": pl.Series([], dtype=pl.Null),
}
BOUNDED = [
    Annotated[int, Ge(0)],
    Annotated[Literal[1, 2], Ge(0)],
    Annotated[Literal[1, "x"], Ge(0)],
    Annotated[int | None, Ge(0)],
    Annotated[int | float, Ge(0)],
    Annotated[pl.Int64, Ge(0)],
    Annotated[str, Range(0, 1)],
]


@pytest.mark.parametrize("dtype", BOUND_COLUMNS)
@pytest.mark.parametrize("annotation", BOUNDED, ids=str)
def test_dtype_is_checked_before_the_bounds_as_dataframe_does(annotation: Any, dtype: str):
    """A column of another type reports its dtype rather than that a bound cannot order it"""

    class Schema(Protocol):
        a: annotation  # pyright: ignore[reportInvalidTypeForm]

    df = pl.DataFrame({"a": BOUND_COLUMNS[dtype]})
    try:
        DataFrame[Schema](df)
    except ValidationError as error:
        first_line = str(error).partition("\n")[0]
        with pytest.raises(ValidationError, match=f"^{re.escape(first_line)}$"):
            LazyFrame[Schema](df.lazy())
    else:
        LazyFrame[Schema](df.lazy())


class IntOrStr(Protocol):
    a: int | str


class ReadOnlyScore(Protocol):
    @property
    def score(self) -> int: ...

    name: str


def test_property_is_a_read_only_column():
    """A property is part of the Protocol for type checkers, so it is a column too"""
    with pytest.raises(ValidationError, match="score"):
        LazyFrame[ReadOnlyScore](pl.LazyFrame({"name": ["a"]})).collect()


class Int64DtypeColumns(Protocol):
    value: pl.Int64


def test_non_optional_dtype_column_rejects_nulls_on_collect():
    lf = LazyFrame[Int64DtypeColumns](pl.LazyFrame({"value": [1, None]}))

    with pytest.raises(ValidationError, match="is non-optional but contains null"):
        lf.collect()
