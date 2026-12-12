"""Tests for LazyFrame[Schema] support."""

import copy
from collections.abc import Callable
from typing import Literal, Protocol

import pytest

pytest.importorskip("polars")

import polars as pl
from polars.testing import assert_frame_equal

from pavise.exceptions import ValidationError
from pavise.polars import DataFrame, LazyFrame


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
