from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Annotated, Any, Optional, get_args

import numpy as np
import pandas as pd
import pytest

from pavise.validators import Custom, Ge, Gt, In, Le, Lt, MaxLen, MinLen, Range, Regex, Unique

# Bound does not name numpy's numbers and datetime64 / timedelta64, which pavise accepts
_np_bound: Any = np
# Bound does not name NaTType, which pandas' stubs say a Timestamp may be
_pd_bound: Any = pd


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


# Pairs of validators whose values compare equal (or that numpy cannot compare) but differ
# in type, dtype or unit
_DIFFERENT_TYPES = [
    pytest.param(In([1]), In([1.0]), id="int-float"),
    pytest.param(In([True]), In([1]), id="bool-int"),
    pytest.param(Ge(1.0), Ge(_np_bound.float64(1.0)), id="float-float64"),
    pytest.param(
        Ge(datetime(2024, 1, 1)), Ge(_pd_bound.Timestamp(2024, 1, 1)), id="datetime-Timestamp"
    ),
    pytest.param(Le(timedelta(days=1)), Le(_np_bound.timedelta64(1, "D")), id="timedelta-numpy"),
    pytest.param(
        Ge(_np_bound.timedelta64(1, "D")),
        Ge(_np_bound.timedelta64(86_400 * 10**12, "ps")),
        id="days-picoseconds",
    ),
    pytest.param(
        Range(_np_bound.timedelta64(1, "D"), _np_bound.timedelta64(2, "D")),
        Range(_np_bound.timedelta64(86_400 * 10**12, "ps"), _np_bound.timedelta64(2, "D")),
        id="range-days-picoseconds",
    ),
    pytest.param(
        In([_np_bound.timedelta64(1, "D")]),
        In([_np_bound.timedelta64(86_400 * 10**12, "ps")]),
        id="in-days-picoseconds",
    ),
    pytest.param(
        In([_np_bound.datetime64("2024-01-01")]),
        In([_np_bound.datetime64("2024-01-01T00:00:00.000000000000")]),
        id="in-datetime64-days-picoseconds",
    ),
    pytest.param(In([(1, "a")]), In([(1.0, "a")]), id="nested-int-float"),
    pytest.param(In([frozenset({1})]), In([frozenset({1.0})]), id="frozenset-int-float"),
    pytest.param(In([{"a": 1}]), In([{"a": 1.0}]), id="dict-value-int-float"),
    pytest.param(In([{1: "a"}]), In([{1.0: "a"}]), id="dict-key-int-float"),
]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(("first", "second"), _DIFFERENT_TYPES)
def test_validators_of_values_of_other_types_are_unequal(first: Any, second: Any) -> None:
    """Validators compare their values by type as well, and never raise while comparing:
    https://github.com/kitagry/pavise/issues/185"""
    assert first != second
    assert not (first == second)
    assert first == type(first)(**vars(first))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(("first", "second"), _DIFFERENT_TYPES)
def test_annotated_keeps_its_own_validator(first: Any, second: Any) -> None:
    """typing caches Annotated by equality, so an equal validator of another annotation would
    stand in for this one, and numpy raised comparing values of some units"""
    Annotated[Any, first]
    # Another test may have cached a validator equal to this one, which may stand in for it
    kept = get_args(Annotated[Any, second])[1]
    assert kept == second
    # == alone would pass if the equality under test wrongly let `first` stand in for `second`
    assert repr(kept) == repr(second)


class _Unequal:
    """A value whose comparison raises, as numpy's do between some units"""

    def __eq__(self, other: object) -> bool:
        raise OverflowError("cannot compare")

    __hash__ = object.__hash__


def test_validators_of_values_that_raise_on_comparison_are_unequal() -> None:
    assert In([_Unequal()]) != In([_Unequal()])


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: In([[1, 2], {"a": 1}]), id="unhashable"),
        pytest.param(lambda: In([{1, 2}, frozenset({"a"}), {"a": [1]}]), id="sets-and-dicts"),
        pytest.param(lambda: In([_np_bound.timedelta64(1, "D"), 1.5, "a", None]), id="mixed"),
        pytest.param(lambda: Ge(_np_bound.datetime64("2024-01-01", "ns")), id="numpy"),
        pytest.param(lambda: Range(Decimal("1.0"), Decimal("2")), id="decimal"),
    ],
)
def test_equal_validators_of_any_values_have_equal_hashes(make: Any) -> None:
    """Equal validators hash alike, even with values Python cannot hash"""
    first, second = make(), make()
    assert first == second
    assert hash(first) == hash(second)


@pytest.mark.parametrize("make", VALIDATORS)
def test_validator_can_be_wrapped_in_optional(make: Any) -> None:
    annotation = Optional[Annotated[int, make()]]  # noqa: UP045 - same union as `X | None`
    assert annotation is not None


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
