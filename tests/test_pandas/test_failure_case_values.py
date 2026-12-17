"""The rows and values failure_cases gives on pandas, whatever the dtypes (#299)."""

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from pavise._pandas.nested import _row_values
from pavise._pandas.validation import _null_error
from pavise._pandas.validator_impl import _to_python_scalar, invalid_values


def _one_by_one(series: pd.Series, mask: pd.Series) -> list[tuple[Any, Any]]:
    """What failure_cases has always given: each label and value made a Python scalar."""
    invalid = series.iloc[np.flatnonzero(mask.to_numpy(dtype=bool))]
    return [
        (_to_python_scalar(row), _to_python_scalar(value))
        for row, value in zip(invalid.index, invalid.to_list())
    ]


SERIES = {
    "int64": pd.Series([1, 2, 3]),
    "Int64 with NA": pd.Series([1, None, 3], dtype="Int64"),
    "float64 with NaN": pd.Series([1.5, np.nan, 3.0]),
    "Float64": pd.Series([1.5, None, 3.0], dtype="Float64"),
    "bool": pd.Series([True, False, True]),
    "boolean": pd.Series([True, None, False], dtype="boolean"),
    "object of numpy scalars": pd.Series([np.int64(1), np.float64(2.5), "x"], dtype=object),
    "object of tuples": pd.Series([(np.int64(1), 2), (3, 4), None], dtype=object),
    "str": pd.Series(["a", "b", None], dtype="str"),
    "string": pd.Series(["a", None, "c"], dtype="string"),
    "category": pd.Series([1, 2, 1], dtype="category"),
    "datetime64": pd.Series(pd.to_datetime(["2026-01-01", None, "2026-01-03"])),
    "datetime64 with time zone": pd.Series(
        pd.to_datetime(["2026-01-01", "2026-01-02", None]).tz_localize("Asia/Tokyo")
    ),
    "timedelta64": pd.Series(pd.to_timedelta(["1s", None, "3s"])),
    "date objects": pd.Series([date(2026, 1, 1), None, date(2026, 1, 3)], dtype=object),
    "arrow int64": pd.Series([1, None, 3], dtype=pd.ArrowDtype(pa.int64())),
    "arrow list": pd.Series([[1], None, [2, 3]], dtype=pd.ArrowDtype(pa.list_(pa.int64()))),
}

INDEXES = {
    "range": None,
    "int64 labels": pd.Index([10, 20, 30]),
    "float labels": pd.Index([1.5, 2.5, 3.5]),
    "str labels": pd.Index(["a", "b", "c"]),
    "object of numpy ints": pd.Index([np.int64(1), np.int64(2), "x"], dtype=object),
    "datetime labels": pd.DatetimeIndex(["2026-01-01", "2026-01-02", "2026-01-03"]),
    "MultiIndex": pd.MultiIndex.from_tuples([(1, "a"), (1, "b"), (2, "a")]),
    "MultiIndex of numpy ints": pd.MultiIndex.from_arrays(
        [pd.Index([np.int64(1), np.int64(2), "x"], dtype=object), ["a", "b", "c"]]
    ),
    "object of nested tuples": pd.Index([(1, (np.int64(2),)), (3, (4,)), "x"], dtype=object),
}


@pytest.mark.parametrize("index", INDEXES)
@pytest.mark.parametrize("dtype", SERIES)
def test_failures_are_the_python_values_of_each_row_and_value(dtype: str, index: str):
    series = SERIES[dtype].copy()
    if INDEXES[index] is not None:
        series.index = INDEXES[index]
    mask = pd.Series([True, True, True], index=series.index)

    expected = _one_by_one(series, mask)
    actual = list(invalid_values(series, mask)())

    assert actual == expected or _same_with_nulls(actual, expected)
    assert [(type(r), type(v)) for r, v in actual] == [(type(r), type(v)) for r, v in expected]


@pytest.mark.parametrize("index", INDEXES)
def test_null_failures_are_the_python_labels_of_each_null_row(index: str):
    series = pd.Series([None, None, None], dtype="Int64")
    if INDEXES[index] is not None:
        series.index = INDEXES[index]

    actual = [(case.row, case.value) for case in _null_error(series, "a").failure_cases]

    expected = [(_to_python_scalar(row), None) for row in series.index]
    # repr also tells a numpy scalar inside a label's tuple from a Python one (numpy >= 2)
    assert repr(actual) == repr(expected)
    assert [type(r) for r, _ in actual] == [type(r) for r, _ in expected]


@pytest.mark.parametrize("index", INDEXES)
def test_nested_failures_are_the_python_labels_of_each_position(index: str):
    series = pd.Series([1, 2, 3])
    if INDEXES[index] is not None:
        series.index = INDEXES[index]
    positions = np.array([2, 0, 2], dtype=np.intp)

    actual = _row_values(series, positions, pa.array([30, 10, 31]))()

    expected = [
        (_to_python_scalar(series.index[pos]), value) for pos, value in [(2, 30), (0, 10), (2, 31)]
    ]
    # repr also tells a numpy scalar inside a label's tuple from a Python one (numpy >= 2)
    assert repr(actual) == repr(expected)
    assert [type(r) for r, _ in actual] == [type(r) for r, _ in expected]


def test_failures_keep_only_the_marked_rows_in_order():
    series = pd.Series([5, 6, 7, 8], index=[40, 30, 20, 10])
    mask = pd.Series([False, True, False, True], index=series.index)

    assert list(invalid_values(series, mask)()) == [(30, 6), (10, 8)]


def _same_with_nulls(actual: list[Any], expected: list[Any]) -> bool:
    # NaN and NA are not equal to themselves, so compare them by identity or by being null
    def same(a: Any, b: Any) -> bool:
        if a is b:
            return True
        try:
            return bool(a == b) or (pd.isna(a) and pd.isna(b))
        except (TypeError, ValueError):
            return False

    return all(
        same(ar, er) and same(av, ev) for (ar, av), (er, ev) in zip(actual, expected, strict=True)
    )
