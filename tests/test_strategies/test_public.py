"""The public modules pavise.strategies.pandas and pavise.strategies.polars."""

import importlib
import sys
from typing import Annotated, Protocol

import pytest
from hypothesis import given, settings

from pavise.pandas import DataFrame as PandasDataFrame
from pavise.polars import DataFrame as PolarsDataFrame
from pavise.strategies import pandas as pandas_strategies
from pavise.strategies import polars as polars_strategies
from pavise.validators import Range


class UserSchema(Protocol):
    name: str
    age: Annotated[int | None, Range(0, 150)]


def test_pandas_dataframes_draws_pandas_dataframes_of_the_schema():
    @settings(max_examples=20, database=None, deadline=None)
    @given(pandas_strategies.dataframes(UserSchema, min_rows=1, max_rows=30))
    def check(df: PandasDataFrame[UserSchema]):
        assert isinstance(df, PandasDataFrame)
        assert 1 <= len(df) <= 30

    check()


def test_polars_dataframes_draws_polars_dataframes_of_the_schema():
    @settings(max_examples=20, database=None, deadline=None)
    @given(polars_strategies.dataframes(UserSchema, min_rows=1, max_rows=30))
    def check(df: PolarsDataFrame[UserSchema]):
        assert isinstance(df, PolarsDataFrame)
        assert 1 <= len(df) <= 30

    check()


@pytest.mark.parametrize(
    ("module", "missing", "extra"),
    [
        ("pavise.strategies.pandas", "hypothesis", "pavise[pandas,hypothesis]"),
        ("pavise.strategies.pandas", "numpy", "pavise[pandas,hypothesis]"),
        ("pavise.strategies.pandas", "pandas", "pavise[pandas,hypothesis]"),
        ("pavise.strategies.polars", "hypothesis", "pavise[polars,hypothesis]"),
        ("pavise.strategies.polars", "numpy", "pavise[polars,hypothesis]"),
        ("pavise.strategies.polars", "polars", "pavise[polars,hypothesis]"),
    ],
)
def test_a_missing_dependency_tells_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch, module: str, missing: str, extra: str
):
    for name in list(sys.modules):
        if name == missing or name.startswith((f"{missing}.", "pavise.strategies.")):
            monkeypatch.delitem(sys.modules, name)
    # A None entry makes importing the module raise ImportError
    monkeypatch.setitem(sys.modules, missing, None)

    with pytest.raises(ImportError, match=rf"pip install '{extra}'".replace("[", r"\[")):
        importlib.import_module(module)
