"""Every supported combination of type and validators generates DataFrames that validate."""

from dataclasses import make_dataclass
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from hypothesis.errors import InvalidArgument

from pavise._strategies.strategy import Backend, dataframes
from pavise.validators import Ge, Gt, In, Le, Lt, MaxLen, MinLen, Range, Unique

ORDERED_VALUES: dict[type, st.SearchStrategy[Any]] = {
    int: st.integers(-(2**63) + 2, 2**63 - 3),
    float: st.floats(-1e300, 1e300),
    datetime: st.datetimes(datetime(1800, 1, 1), datetime(2200, 1, 1)),
    date: st.dates(date(1800, 1, 1), date(2200, 1, 1)),
    timedelta: st.timedeltas(timedelta(days=-30_000), timedelta(days=30_000)),
}


@st.composite
def column_types(draw: st.DrawFn) -> Any:
    kind: Any = draw(st.sampled_from([*ORDERED_VALUES, str, bool, Literal]))
    validators: list[Any] = []
    if kind is Literal:
        values = draw(st.lists(st.text(max_size=5), min_size=1, max_size=5, unique=True))
        base: Any = Literal[tuple(values)]
    elif kind is str:
        base = str
        low = draw(st.integers(0, 10))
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
            validator = draw(st.sampled_from([Range(low, high), Ge(low), Gt(low), Le(high)]))
            validators.append(validator)
            if draw(st.booleans()):
                validators.append(Lt(high))
        # pandas 3 does not match dates in a date column: https://github.com/kitagry/pavise/issues/134
        elif kind is not date and draw(st.booleans()):
            validators.append(In([low, high]))
    if draw(st.booleans()):
        validators.append(Unique())
    # pandas' In rejects nulls: https://github.com/kitagry/pavise/issues/133
    nullable_allowed = not any(isinstance(v, In) for v in validators)
    if nullable_allowed and draw(st.booleans()):
        base = base | None
    return Annotated[(base, *validators)] if validators else base


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@settings(
    max_examples=200,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(data=st.data(), types=st.lists(column_types(), min_size=1, max_size=4))
def test_generated_dataframes_validate_for_random_schemas(
    backend: Backend, data: st.DataObject, types: list[Any]
):
    schema = make_dataclass("Schema", [(f"c{i}", t) for i, t in enumerate(types)])

    try:
        strategy = dataframes(schema, backend, max_rows=200)
    except InvalidArgument as e:
        # Bounds such as Gt(1) and Lt(2) on an int column leave no value
        assume("no value satisfies" not in str(e))
        raise
    # The strategy validates what it generates, so a broken DataFrame raises here
    df = data.draw(strategy)

    assert len(df) <= 200
