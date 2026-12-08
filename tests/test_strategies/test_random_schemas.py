"""Every supported combination of type and validators generates DataFrames that validate."""

import warnings
from dataclasses import make_dataclass
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import polars as pl
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument

from pavise._strategies.strategy import Backend, dataframes
from pavise.checks import unique
from pavise.types import NotRequiredColumn
from pavise.validators import Custom, Ge, Gt, In, Le, Lt, MaxLen, MinLen, Range, Regex, Unique

ORDERED_VALUES: dict[type, st.SearchStrategy[Any]] = {
    int: st.integers(-(2**63) + 2, 2**63 - 3),
    float: st.floats(-1e300, 1e300),
    datetime: st.datetimes(datetime(1800, 1, 1), datetime(2200, 1, 1)),
    date: st.dates(date(1800, 1, 1), date(2200, 1, 1)),
    timedelta: st.timedeltas(timedelta(days=-30_000), timedelta(days=30_000)),
}
# Units that hold the values of ORDERED_VALUES exactly
NUMPY_UNITS: dict[type, list[str]] = {
    datetime: ["us", "ns"],
    date: ["D", "s", "ns"],
    timedelta: ["us", "ns"],
}


def _as_numpy(value: date | timedelta, unit: str) -> Any:
    if isinstance(value, timedelta):
        return np.timedelta64(value).astype(f"timedelta64[{unit}]")
    return np.datetime64(value).astype(f"datetime64[{unit}]")


REGEXES = [r"[a-z]{0,8}", r"[A-Z]{2}-\d{3}", r"(foo|bar)+", r"\w*@\w+\.com"]


def is_lucky(value: Any) -> bool:
    """Rejects about a third of the values, of any type."""
    return hash(value) % 3 != 0


OVERRIDDEN_TYPES: list[tuple[Any, st.SearchStrategy[Any]]] = [
    (list[int], st.lists(st.integers(-5, 5), max_size=3)),
    (list[str] | None, st.lists(st.text(max_size=3), max_size=3)),
    (int | str, st.one_of(st.integers(), st.text(max_size=3))),
    (Annotated[int | str, Unique()], st.one_of(st.integers(0, 3), st.sampled_from(["a", "b"]))),
    (Any, st.integers()),
]

# Dtypes that can stand for each Python type, written as classes so that they take "| None"
DTYPES: dict[str, dict[Any, list[Any]]] = {
    "pandas": {
        int: [pd.Int8Dtype, pd.Int32Dtype, pd.Int64Dtype, pd.UInt16Dtype],
        float: [pd.Float32Dtype, pd.Float64Dtype],
        bool: [pd.BooleanDtype],
        str: [pd.StringDtype],
    },
    "polars": {
        int: [pl.Int8, pl.Int16, pl.Int64, pl.UInt32],
        float: [pl.Float32, pl.Float64],
        bool: [pl.Boolean],
        str: [pl.String, pl.Categorical],
        date: [pl.Date],
        datetime: [pl.Datetime],
        timedelta: [pl.Duration],
    },
}


@st.composite
def column_types(draw: st.DrawFn, backend: Backend, index: bool = False) -> Any:
    kinds: list[Any] = [*ORDERED_VALUES, str, bool]
    # pavise does not validate a Literal index
    kind: Any = draw(st.sampled_from(kinds if index else [*kinds, Literal]))
    validators: list[Any] = []
    if kind is Literal:
        values = draw(st.lists(st.text(max_size=5), min_size=1, max_size=5, unique=True))
        base: Any = Literal[tuple(values)]
    elif kind is str:
        base = str
        low = draw(st.integers(0, 10))
        if draw(st.booleans()):
            validators.append(Regex(draw(st.sampled_from(REGEXES))))
        else:
            if draw(st.booleans()):
                validators.append(MinLen(low))
            if draw(st.booleans()):
                validators.append(MaxLen(draw(st.integers(low, 30))))
    elif kind is bool:
        base = bool
    else:
        base = kind
        ordered = ORDERED_VALUES[kind]
        low, high = sorted([draw(ordered), draw(ordered)])
        if low != high and draw(st.booleans()):
            if kind is not int and kind is not float and draw(st.booleans()):
                # Bounds compare numpy's values exactly, and the strategies round them inwards
                low, high = (
                    _as_numpy(v, draw(st.sampled_from(NUMPY_UNITS[kind]))) for v in (low, high)
                )
            validator = draw(st.sampled_from([Range(low, high), Ge(low), Gt(low), Le(high)]))
            validators.append(validator)
            if draw(st.booleans()):
                validators.append(Lt(high))
        elif draw(st.booleans()):
            if kind is date and draw(st.booleans()):
                # In reads a naive datetime at midnight as its date on a date column
                low = datetime.combine(low, datetime.min.time())
            if kind is not int and kind is not float and draw(st.booleans()):
                # In reads a datetime64 or timedelta64 as the datetime or timedelta it holds
                high = _as_numpy(high, draw(st.sampled_from(NUMPY_UNITS[kind])))
            validators.append(In([low, high]))
    if index:
        # pavise validates the pandas index against Python types only
        dtypes: list[Any] = []
    else:
        dtypes = DTYPES[backend].get(base, [])
    if dtypes and draw(st.booleans()):
        base = draw(st.sampled_from(dtypes))
    if draw(st.booleans()):
        validators.append(Custom(is_lucky, "unlucky"))
    if draw(st.booleans()):
        validators.append(Unique())
    if draw(st.booleans()):
        base = base | None
    return Annotated[(base, *validators)] if validators else base


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@settings(
    max_examples=200,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(data=st.data())
def test_generated_dataframes_validate_for_random_schemas(backend: Backend, data: st.DataObject):
    types = data.draw(st.lists(column_types(backend), min_size=1, max_size=4))
    types = [NotRequiredColumn[t] if data.draw(st.booleans()) else t for t in types]
    fields = [(f"c{i}", t) for i, t in enumerate(types)]
    # Columns the generator does not make, with values from overrides
    overrides = {}
    for i, (annotation, values) in enumerate(
        data.draw(st.lists(st.sampled_from(OVERRIDDEN_TYPES), max_size=2))
    ):
        fields.append((f"o{i}", annotation))
        overrides[f"o{i}"] = values
    if data.draw(st.booleans()):
        fields.insert(0, ("__index__", data.draw(column_types(backend, index=True))))
    schema = make_dataclass("Schema", fields)
    if len(types) >= 2 and data.draw(st.booleans()):
        names = [f"c{i}" for i in range(len(types))]
        key = data.draw(st.lists(st.sampled_from(names), min_size=2, max_size=3, unique=True))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            schema = unique(*key)(schema)

    try:
        strategy = dataframes(schema, backend, max_rows=200, overrides=overrides)
    except InvalidArgument as e:
        # Bounds such as Gt(1) and Lt(2) on an int column leave no value, and Unique on
        # single-precision floats, or keys over them, are not generated
        assume(
            "no value satisfies" not in str(e)
            and "Unique on a Float32" not in str(e)
            and "single-precision" not in str(e)
        )
        raise
    # The strategy validates what it generates, so a broken DataFrame raises here
    try:
        df = data.draw(strategy)
    except InvalidArgument as e:
        # Custom may reject every value of a column with very few, such as Range(5, 6)
        assume("still rejected" not in str(e))
        raise

    assert len(df) <= 200
