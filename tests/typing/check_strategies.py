# pyright: reportUnnecessaryTypeIgnoreComment=true
"""Type checking cases for pavise.strategies, verified by pyright and never run.

A line expected to fail carries ``# pyright: ignore[<rule>]``; if pyright stops reporting
the error there, the ignore becomes unnecessary and pyright fails.
"""

from typing import Protocol

from hypothesis import given
from hypothesis.strategies import SearchStrategy
from typing_extensions import assert_type

from pavise.pandas import DataFrame as PandasDataFrame
from pavise.polars import DataFrame as PolarsDataFrame
from pavise.strategies import pandas as pandas_strategies
from pavise.strategies import polars as polars_strategies


class UserSchema(Protocol):
    name: str
    age: int


class OrderSchema(Protocol):
    order_id: int


assert_type(pandas_strategies.dataframes(UserSchema), SearchStrategy[PandasDataFrame[UserSchema]])
assert_type(polars_strategies.dataframes(UserSchema), SearchStrategy[PolarsDataFrame[UserSchema]])


@given(pandas_strategies.dataframes(UserSchema))
def test_users(df: PandasDataFrame[UserSchema]) -> None: ...


# A strategy for one schema is no strategy for a schema with other columns
orders: SearchStrategy[PandasDataFrame[OrderSchema]] = pandas_strategies.dataframes(UserSchema)  # pyright: ignore[reportAssignmentType]
