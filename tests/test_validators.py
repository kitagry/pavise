from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Annotated, Any, Optional

import numpy as np
import pandas as pd
import pytest

from pavise.validators import Custom, Ge, Gt, In, Le, Lt, MaxLen, MinLen, Range, Regex, Unique


def _is_positive(value: Any) -> bool:
    return value > 0


VALIDATORS = [
    lambda: Range(0, 10),
    lambda: Ge(0),
    lambda: Gt(0),
    lambda: Le(0),
    lambda: Lt(0),
    lambda: Unique(),
    lambda: In(["a", "b"]),
    lambda: Regex("a+"),
    lambda: MinLen(1),
    lambda: MaxLen(1),
    lambda: Custom(_is_positive, "must be positive"),
]


@pytest.mark.parametrize("make", VALIDATORS)
def test_equal_validators_have_equal_hashes(make: Any) -> None:
    """Validators stay hashable for compatibility, so code may put them in sets"""
    assert hash(make()) == hash(make())


@pytest.mark.parametrize("make", VALIDATORS)
def test_validator_can_be_wrapped_in_optional(make: Any) -> None:
    annotation = Optional[Annotated[int, make()]]  # noqa: UP045 - same union as `X | None`
    assert annotation is not None


# Bound does not name numpy's numbers and datetime64 / timedelta64, which pavise accepts
_np_bound: Any = np


@pytest.mark.parametrize(
    "bound",
    [
        pytest.param(float("nan"), id="nan"),
        pytest.param(-float("nan"), id="negative-nan"),
        pytest.param(_np_bound.float32("nan"), id="numpy-nan"),
        pytest.param(Decimal("NaN"), id="decimal-nan"),
        pytest.param(Decimal("sNaN"), id="decimal-snan"),
        pytest.param(_np_bound.datetime64("NaT", "ns"), id="datetime64-nat"),
        pytest.param(_np_bound.timedelta64("NaT", "ns"), id="timedelta64-nat"),
        pytest.param(pd.NaT, id="pandas-nat"),
        pytest.param(pd.NA, id="pandas-na"),
        pytest.param(None, id="none"),
    ],
)
@pytest.mark.parametrize("validator", [Ge, Gt, Le, Lt])
def test_bounds_that_bound_nothing_are_refused_on_creation(validator: Any, bound: Any) -> None:
    """
    NaN, NaT, NA and None compare with no value, so the backends read them differently; such
    a bound is a mistake in the schema: https://github.com/kitagry/pavise/issues/175
    """
    with pytest.raises(ValueError, match=f"{validator.__name__} bound .* bounds nothing"):
        validator(bound)


@pytest.mark.parametrize(
    ("low", "high"),
    [
        pytest.param(float("nan"), 1.0, id="min"),
        pytest.param(0.0, float("nan"), id="max"),
        pytest.param(Decimal("NaN"), Decimal("NaN"), id="both"),
    ],
)
def test_range_refuses_either_bound_that_bounds_nothing(low: Any, high: Any) -> None:
    with pytest.raises(ValueError, match="Range bound .* bounds nothing"):
        Range(low, high)


@pytest.mark.parametrize(
    "bound",
    [
        0,
        1.5,
        float("inf"),
        Decimal("1.5"),
        Decimal("Infinity"),
        datetime(2024, 1, 1),
        date(2024, 1, 1),
        timedelta(1),
        time(12),
        _np_bound.datetime64("2024-01-01"),
        _np_bound.timedelta64(1, "s"),
        pd.Timestamp(2024, 1, 1),
    ],
)
def test_bounds_that_bound_something_are_kept(bound: Any) -> None:
    assert Ge(bound).value is bound
