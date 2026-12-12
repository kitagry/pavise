"""Tests for pavise.polars.collect_all and collect_all_async"""

import asyncio
import importlib.util
import inspect
import warnings
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal, Protocol

import pytest

pytest.importorskip("polars")

import polars as pl
from polars.testing import assert_frame_equal

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, LazyFrame, collect_all, collect_all_async


class SimpleSchema(Protocol):
    a: int


class StatusSchema(Protocol):
    status: Literal["ok"]


requires_gevent = pytest.mark.skipif(
    importlib.util.find_spec("gevent") is None, reason="gevent is not installed"
)
requires_lazy_collect_all = pytest.mark.skipif(
    "lazy" not in inspect.signature(pl.collect_all).parameters,
    reason="this polars has no lazy argument of collect_all",
)
# polars 1.0 ignores unknown keyword arguments of collect_all, so check the signature
requires_engine = pytest.mark.skipif(
    "engine" not in inspect.signature(pl.collect_all).parameters,
    reason="this polars has no engine argument of collect_all",
)


class TestCollectAll:
    """collect_all() validates the results of LazyFrame[Schema] inputs"""

    def test_returns_typed_dataframes_in_input_order(self):
        typed = LazyFrame[SimpleSchema](pl.LazyFrame({"a": [1, 2]}))
        plain = pl.LazyFrame({"b": ["x"]})

        typed_result, plain_result = collect_all([typed, plain])

        expected: type = DataFrame[SimpleSchema]
        assert isinstance(typed_result, expected)
        assert_frame_equal(typed_result, pl.DataFrame({"a": [1, 2]}))
        assert type(plain_result) is pl.DataFrame
        assert_frame_equal(plain_result, pl.DataFrame({"b": ["x"]}))

    def test_validates_values(self):
        lf = LazyFrame[StatusSchema](pl.LazyFrame({"status": ["bad"]}))

        with pytest.raises(ValidationError, match="status"):
            collect_all([pl.LazyFrame({"a": [1]}), lf])

    def test_unparameterized_lazyframe_returns_dataframe(self):
        (result,) = collect_all([LazyFrame(pl.LazyFrame({"a": [1, 2]}))])

        assert type(result) is DataFrame
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))

    def test_accepts_a_generator(self):
        frames = (LazyFrame[SimpleSchema](pl.LazyFrame({"a": [i]})) for i in range(2))

        results = collect_all(frames)

        expected: type = DataFrame[SimpleSchema]
        assert all(isinstance(r, expected) for r in results)
        assert [r["a"].to_list() for r in results] == [[0], [1]]

    @requires_engine
    def test_with_engine_validates_values(self):
        lf = LazyFrame[StatusSchema](pl.LazyFrame({"status": ["bad"]}))

        with pytest.raises(ValidationError, match="status"):
            collect_all([lf], engine="streaming")

    @requires_lazy_collect_all
    def test_lazy_returns_lazyframe(self, tmp_path: Path):
        sink = pl.LazyFrame({"a": [1]}).sink_parquet(tmp_path / "a.parquet", lazy=True)

        with warnings.catch_warnings():
            # polars warns that the lazy argument is unstable
            warnings.simplefilter("ignore")
            result = collect_all([sink], lazy=True)

        assert type(result) is pl.LazyFrame


async def _await(start: Callable[[], Awaitable[list[pl.DataFrame]]]) -> list[pl.DataFrame]:
    # polars binds the result to the event loop running when collect_all_async() is called
    return await start()


class TestCollectAllAsync:
    """collect_all_async() validates the results of LazyFrame[Schema] inputs"""

    def test_await_returns_typed_dataframes(self):
        typed = LazyFrame[SimpleSchema](pl.LazyFrame({"a": [1, 2]}))
        plain = pl.LazyFrame({"b": ["x"]})

        typed_result, plain_result = asyncio.run(_await(lambda: collect_all_async([typed, plain])))

        expected: type = DataFrame[SimpleSchema]
        assert isinstance(typed_result, expected)
        assert_frame_equal(typed_result, pl.DataFrame({"a": [1, 2]}))
        assert type(plain_result) is pl.DataFrame

    def test_await_validates_values(self):
        lf = LazyFrame[StatusSchema](pl.LazyFrame({"status": ["bad"]}))

        with pytest.raises(ValidationError, match="status"):
            asyncio.run(_await(lambda: collect_all_async([lf])))

    @requires_gevent
    def test_gevent_get_returns_typed_dataframes(self):
        lf = LazyFrame[SimpleSchema](pl.LazyFrame({"a": [1, 2]}))

        (result,) = collect_all_async([lf], gevent=True).get()

        expected: type = DataFrame[SimpleSchema]
        assert isinstance(result, expected)
        assert_frame_equal(result, pl.DataFrame({"a": [1, 2]}))

    @requires_gevent
    def test_gevent_get_validates_values(self):
        lf = LazyFrame[StatusSchema](pl.LazyFrame({"status": ["bad"]}))

        with pytest.raises(ValidationError, match="status"):
            collect_all_async([lf], gevent=True).get()
