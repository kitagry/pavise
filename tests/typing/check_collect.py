"""Type checking cases for LazyFrame.collect and its variants, verified by pyright and never run."""

from collections.abc import Awaitable
from typing import Protocol, assert_type

import polars as pl

from pavise.polars import (
    DataFrame,
    GeventDataFrameResult,
    InProcessQuery,
    LazyFrame,
    collect_all,
    collect_all_async,
)


class User(Protocol):
    id: int


lf = LazyFrame[User](pl.LazyFrame({"id": [1]}))

assert_type(lf.collect(), DataFrame[User])
assert_type(lf.collect(engine="streaming"), DataFrame[User])
assert_type(lf.collect(background=False), DataFrame[User])

query = lf.collect(background=True)
assert_type(query, InProcessQuery[User])
assert_type(query.fetch(), DataFrame[User] | None)
assert_type(query.fetch_blocking(), DataFrame[User])

assert_type(lf.collect_async(), Awaitable[DataFrame[User]])
assert_type(lf.collect_async(engine="streaming"), Awaitable[DataFrame[User]])

gevent_result = lf.collect_async(gevent=True)
assert_type(gevent_result, GeventDataFrameResult[DataFrame[User]])
assert_type(gevent_result.get(), DataFrame[User])

assert_type(lf.profile(), tuple[DataFrame[User], pl.DataFrame])

assert_type(collect_all([lf, pl.LazyFrame()]), list[pl.DataFrame])
assert_type(collect_all([lf], lazy=True), pl.LazyFrame)
assert_type(collect_all_async([lf]), Awaitable[list[pl.DataFrame]])
assert_type(collect_all_async([lf], gevent=True), GeventDataFrameResult[list[pl.DataFrame]])
