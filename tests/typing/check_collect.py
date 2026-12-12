"""Type checking cases for LazyFrame.collect, verified by pyright and never run."""

from typing import Protocol, assert_type

import polars as pl

from pavise.polars import DataFrame, InProcessQuery, LazyFrame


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
