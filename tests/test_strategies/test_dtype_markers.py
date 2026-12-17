"""Strategies for columns with the integer width and time zone markers."""

from typing import Annotated, Protocol

import pandas as pd
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pavise._strategies.strategy import Backend, dataframes
from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame as PandasDataFrame
from pavise.polars import DataFrame as PolarsDataFrame
from pavise.types import AwareDatetime, Bits, Int8, Int32, NaiveDatetime
from pavise.validators import Ge

BACKENDS: list[Backend] = ["pandas", "polars"]
QUICK = settings(max_examples=30, database=None, deadline=None)


class Marked(Protocol):
    small: Annotated[Int8, Ge(0)]
    count: Int32 | None
    at: NaiveDatetime
    zoned: AwareDatetime | None


@pytest.mark.parametrize("backend", BACKENDS)
@QUICK
@given(data=st.data())
def test_generated_frames_pass_the_markers(backend: Backend, data: st.DataObject):
    df = data.draw(dataframes(Marked, backend, max_rows=5))

    if isinstance(df, pl.DataFrame):
        PolarsDataFrame[Marked](df)
        assert df.schema["small"] == pl.Int8
    else:
        assert isinstance(df, pd.DataFrame)
        PandasDataFrame[Marked](df)
        assert str(df["small"].dtype).lower() == "int8"


class MarkedIndex(Protocol):
    __index__: Annotated[Int32, "id"]
    a: int


@QUICK
@given(data=st.data())
def test_generated_index_passes_its_marker(data: st.DataObject):
    df = data.draw(dataframes(MarkedIndex, "pandas", max_rows=5))

    PandasDataFrame[MarkedIndex](df)


class MisplacedLevelMarker(Protocol):
    __index__: Annotated[tuple[Annotated[str, Bits(32)], int], ("x", "y")]
    a: int


def test_misplaced_level_marker_names_the_level_as_validation_does():
    with pytest.raises(ValidationError, match=r"^Index level 0 \('x'\): Bits\(32\)"):
        dataframes(MisplacedLevelMarker, "pandas")
