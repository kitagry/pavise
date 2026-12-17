"""Properties that tie pavise's rules together, checked on random schemas.

Each rule (validation, make_empty, the strategies, coerce, structural subtyping, the two
backends) is tested on its own elsewhere; these tests check that they agree with each other.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from datetime import date, datetime
from typing import Any, get_args

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from hypothesis import HealthCheck, assume, given, note, settings
from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument

from pavise._strategies.strategy import dataframes
from pavise.exceptions import ValidationError
from pavise.pandas import DataFrame as PandasDataFrame
from pavise.polars import DataFrame as PolarsDataFrame
from pavise.polars import LazyFrame

from .schemas import (
    SCALARS,
    Backend,
    ColumnSpec,
    SchemaSpec,
    build,
    schema_specs,
    subtypes,
    supertypes,
)

# max_examples is left to the profile (see tests/conftest.py)
SETTINGS = settings(
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
FRAMES = {"pandas": PandasDataFrame, "polars": PolarsDataFrame}
BACKENDS = pytest.mark.parametrize("backend", ["pandas", "polars"])


def draw_frame(data: st.DataObject, spec: SchemaSpec, backend: Backend) -> Any:
    try:
        strategy = dataframes(build(spec), backend, max_rows=20, overrides=spec.overrides())
        return data.draw(strategy)
    except InvalidArgument as e:
        # What the strategies say they do not generate: no value within the validators, a
        # unique float32, validators rejecting every value of an override, or a unique key that
        # keeps rejecting generated rows, as with two keys over few values (see the docstring of
        # pavise.strategies.pandas.dataframes)
        message = str(e)
        assume(
            "no value satisfies" not in message
            and "Unique on a Float32" not in message
            and "single-precision" not in message
            and "still rejected" not in message
            and "still had duplicate rows" not in message
        )
        raise


def plain(df: Any) -> Any:
    """The DataFrame as the backend's own class, without the schema."""
    if isinstance(df, pd.DataFrame):
        return pd.DataFrame(df)
    return pl.DataFrame(df)


@BACKENDS
@SETTINGS
@given(data=st.data())
def test_make_empty_validates(backend: Backend, data: st.DataObject):
    """make_empty() gives a DataFrame that passes validation."""
    schema = build(data.draw(schema_specs(backend)))
    frame = FRAMES[backend][schema]
    frame(plain(frame.make_empty()), strict=True)
    if backend == "polars":
        LazyFrame[schema].make_empty().collect()


@BACKENDS
@SETTINGS
@given(data=st.data())
def test_generated_dataframes_validate(backend: Backend, data: st.DataObject):
    """The strategies generate DataFrames that pass validation."""
    spec = data.draw(schema_specs(backend))
    df = draw_frame(data, spec, backend)
    FRAMES[backend][build(spec)](plain(df), strict=True)


@BACKENDS
@SETTINGS
@given(data=st.data())
def test_dataframes_of_a_subtype_validate_against_the_supertype(
    backend: Backend, data: st.DataObject
):
    """A DataFrame of a schema passes for any schema with fewer columns, keys or checks."""
    spec = data.draw(schema_specs(backend))
    supertype = data.draw(supertypes(spec))
    df = draw_frame(data, spec, backend)
    frame = FRAMES[backend][build(supertype)]
    frame(plain(df))
    frame(plain(FRAMES[backend][build(spec)].make_empty()))


@BACKENDS
@SETTINGS
@given(data=st.data())
def test_dataframes_of_an_extending_protocol_validate_against_its_base(
    backend: Backend, data: st.DataObject
):
    """A DataFrame of a Protocol passes for the Protocol it extends."""
    parent = dataclasses.replace(data.draw(schema_specs(backend)), form="protocol")
    child = data.draw(subtypes(parent, backend))
    df = draw_frame(data, child, backend)
    frame = FRAMES[backend][build(parent)]
    frame(plain(df))
    frame(plain(FRAMES[backend][build(child)].make_empty()))


# Columns coerce does not convert yet
KNOWN_COERCE_GAPS: dict[str, tuple[str, ...]] = {
    # pandas validates a list or struct column of Python objects as object, which it rejects
    "pandas": ("list", "struct"),
}

ALL_NULL_DTYPES: dict[str, list[Any]] = {
    "pandas": ["object", "float64", "Int64", "datetime64[ns]", "string", "boolean"],
    "polars": [pl.Null, pl.Float64, pl.String, pl.Int64, pl.Boolean, pl.Date],
}


def all_null(series: Any, dtype: Any) -> Any:
    if isinstance(series, pd.Series):
        return pd.Series([None] * len(series), index=series.index, dtype=dtype, name=series.name)
    return pl.Series(series.name, [None] * len(series), dtype=dtype)


def loosened(series: Any) -> Any:
    """The column with the same values in a looser dtype."""
    if isinstance(series, pd.Series):
        return series.astype(object)
    if series.dtype.is_integer():
        floats = series.cast(pl.Float64)
        # Only while floats hold every value exactly
        if floats.cast(series.dtype, strict=False).equals(series):
            return floats
    return series


def values(series: Any) -> list[Any]:
    """The values, with every kind of null as None."""
    if isinstance(series, pd.Series):
        return [None if _is_null(v) else v for v in series.tolist()]
    # polars 1.0 lists a null struct as a dict of nulls
    return [None if null else v for v, null in zip(series.to_list(), series.is_null())]


def _is_null(value: Any) -> bool:
    # pd.isna checks each item of a list or a dict
    return pd.api.types.is_scalar(value) and bool(pd.isna(value))


@BACKENDS
@SETTINGS
@given(data=st.data())
def test_coerce_gives_valid_dataframes_with_the_same_values(backend: Backend, data: st.DataObject):
    """coerce either raises ValidationError or gives a valid DataFrame with the same values.

    It starts from a valid DataFrame whose columns are given looser dtypes or replaced with
    nulls, so it must succeed unless nulls went where the schema takes none.
    """
    spec = data.draw(schema_specs(backend))
    frame = FRAMES[backend][build(spec)]
    valid = plain(draw_frame(data, spec, backend))
    changed = valid.copy() if backend == "pandas" else valid.clone()
    must_pass = True
    for c in spec.all_columns():
        if c.name not in valid.columns:
            continue
        how = data.draw(st.sampled_from(["keep", "loosen", "nulls"]), label=c.name)
        if c.kind in KNOWN_COERCE_GAPS.get(backend, ()):
            how = "keep"
        if how == "loosen" and c.kind == "literal" and len({type(v) for v in c.literals}) > 1:
            # coerce leaves a Literal of values of several types as it leaves a union: #290
            how = "keep"
        series = valid[c.name] if backend == "pandas" else valid.get_column(c.name)
        if how == "loosen":
            series = loosened(series)
        elif how == "nulls":
            series = all_null(series, data.draw(st.sampled_from(ALL_NULL_DTYPES[backend])))
            # Nulls fail a column that takes none, and repeat in a unique one; a column of
            # nothing is any dtype
            unique = c.unique or any(c.name in key for key in spec.keys)
            must_pass = must_pass and (
                len(series) == 0 or (c.nullable and not (unique and len(series) > 1))
            )
        if backend == "pandas":
            changed[c.name] = series
        else:
            changed = changed.with_columns(series)

    try:
        coerced = frame.coerce(changed)
    except ValidationError:
        assert not must_pass, "coerce rejected values that the schema takes"
        return
    frame(plain(coerced))
    for c in spec.all_columns():
        if c.name in valid.columns:
            assert values(coerced[c.name]) == values(changed[c.name]), c.name


@st.composite
def python_columns(draw: st.DrawFn, spec: SchemaSpec, rows: int) -> dict[str, list[Any]]:
    """Python values for each column: mostly of its type, sometimes of another one."""
    columns = {}
    for c in spec.all_columns():
        if c.not_required and draw(st.booleans()):
            continue
        if draw(st.integers(0, 3)):
            strategy = c.values
        else:
            strategy = draw(st.sampled_from(list(SCALARS.values())))
        nulls = draw(st.sampled_from(["none", "some", "all"]))
        column = []
        for _ in range(rows):
            null = nulls == "all" or (nulls == "some" and draw(st.booleans()))
            column.append(None if null else draw(strategy))
        columns[c.name] = column
    return columns


def pandas_holds(column: list[Any]) -> bool:
    """Whether pandas infers a dtype for the values that keeps their type.

    numpy has no int or bool dtype with nulls, so ints with nulls become float64 and bools with
    nulls become objects.
    """
    present = [v for v in column if v is not None]
    if len(present) == len(column) or not present:
        return True
    return not all(isinstance(v, (int, bool)) for v in present)


def pandas_keeps_in_object(column: ColumnSpec) -> bool:
    """Whether the column is required and of a type whose pandas dtype is object, or a Literal
    of values of such a type alone.

    Without rows, such a column passes in object on pandas, while pl.Null passes only an
    optional column.
    """
    if column.nullable:
        return False
    if column.kind == "literal":
        return {type(v) for v in column.literals} == {str}
    return column.kind == "scalar" and column.python_type in (str, date)


@SETTINGS
@given(data=st.data())
def test_pandas_and_polars_agree(data: st.DataObject):
    """pandas, polars and polars' LazyFrame accept the same schema and data alike.

    The data is built from the same Python values, where pandas infers a dtype that keeps them.
    pandas is left out where its date columns take datetimes, which the polars ones do not.
    """
    spec = data.draw(schema_specs())
    rows = data.draw(st.integers(0, 4))
    columns = data.draw(python_columns(spec, rows))
    assume(
        rows or not any(pandas_keeps_in_object(c) and c.name in columns for c in spec.all_columns())
    )
    assume(all(pandas_holds(column) for column in columns.values()))
    # pandas has no date dtype without pyarrow, so a date column, or a date member of a union,
    # takes datetime64 as well: only the polars backends are compared on such data
    datetimes_for_date = any(
        (c.python_type is date or date in get_args(c.annotation))
        and any(isinstance(v, datetime) for v in columns.get(c.name, []))
        for c in spec.all_columns()
    )
    try:
        polars_df = pl.DataFrame(columns)
    except Exception:
        # Values of mixed types, which polars does not put in one column
        assume(False)
        raise
    pandas_df = pd.DataFrame(columns) if columns else pd.DataFrame(index=range(rows))
    if not rows:
        # pandas gives empty columns float64 from lists, but object from a CSV or a Series, as
        # to columns of only nulls; polars gives both pl.Null
        pandas_df = pandas_df.astype(object)
    for name, dtype in polars_df.schema.items():
        if dtype.is_nested():
            # pandas takes list and struct columns only as pd.ArrowDtype. Built from the values,
            # as polars 1.0 turns null structs into structs of nulls when converting.
            arrow_type = polars_df.get_column(name).to_arrow().type
            pandas_df[name] = pd.Series(
                pa.array(columns[name], type=arrow_type), dtype=pd.ArrowDtype(arrow_type)
            )
    note(f"columns: {[(c.name, c.annotation, c.not_required) for c in spec.all_columns()]}")
    note(f"pandas dtypes: {pandas_df.dtypes.to_dict()}, polars schema: {polars_df.schema}")
    schema = build(spec)
    validations: dict[str, Callable[[], object]] = {
        "polars": lambda: PolarsDataFrame[schema](polars_df)
    }
    if not datetimes_for_date:
        validations["pandas"] = lambda: PandasDataFrame[schema](pandas_df)
    # DataFrame accepts Literal values in a dtype of none of their types, which LazyFrame
    # rejects: #250
    other_type = any(
        {type(v) for v in columns.get(c.name, []) if v is not None} - {type(v) for v in c.literals}
        for c in spec.all_columns()
        if c.kind == "literal"
    )
    if not other_type:
        validations["polars lazy"] = lambda: LazyFrame[schema](polars_df.lazy()).collect()
    # With pandas and LazyFrame both left out, polars has nothing to agree with
    assume(len(validations) > 1)
    outcomes = {}
    for name, validate in validations.items():
        try:
            validate()
            outcomes[name] = "valid"
        except ValidationError as e:
            outcomes[name] = f"invalid: {str(e).splitlines()[0]}"
    assert len({outcome == "valid" for outcome in outcomes.values()}) == 1, outcomes
