"""Columns annotated with a pandas or polars dtype: the kind of values to generate for them, and
the dtype to give the generated column.

Only dtypes that hold values the generator makes are mapped here; anything else is rejected when
the strategy is created.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from hypothesis.errors import InvalidArgument

if TYPE_CHECKING:
    from pavise._strategies.plan import Kind

INT64_MAX = 2**63 - 1


@dataclass(frozen=True)
class DtypeSpec:
    """What a dtype annotation asks for.

    ``low`` and ``high`` bound the values the dtype holds, in the column's unit. ``choices`` are
    the only values it holds (its categories). ``float32`` columns hold single-precision floats,
    ``time_zone`` columns hold datetimes in that time zone, and ``step`` is the dtype's time unit
    in microseconds when it is coarser than them.
    """

    kind: Kind
    dtype: Any
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] | None = None
    float32: bool = False
    time_zone: str | None = None
    step: int = 1


def dtype_spec(name: str, annotation: Any, backend: str) -> DtypeSpec | None:
    """The spec of a dtype annotation, or None if ``annotation`` is no pandas or polars dtype.

    Raises InvalidArgument for a dtype of the other backend, or one that cannot be generated.
    """
    pandas = _is_pandas_dtype(annotation)
    polars = not pandas and _is_polars_dtype(annotation)
    if not pandas and not polars:
        return None
    label = dtype_label(annotation)
    if pandas and backend != "pandas":
        raise InvalidArgument(
            f"column {name!r}: {label} is a pandas dtype, which a {backend} DataFrame cannot hold"
        )
    if polars and backend != "polars":
        raise InvalidArgument(
            f"column {name!r}: {label} is a polars dtype, which a {backend} DataFrame cannot hold"
        )
    spec = _pandas_spec(annotation) if pandas else _polars_spec(annotation)
    if spec is None:
        raise InvalidArgument(f"column {name!r}: {label} columns cannot be generated yet")
    return spec


def marker_annotation(marker: Any, backend: str) -> Any:
    """The dtype annotation that generates a column of the marker's dtypes, or None if the
    column's type generates them already (naive datetimes)."""
    from pavise.types import Naive

    if isinstance(marker, Naive):
        return None
    if backend == "pandas":
        import pandas as pd

        from pavise._pandas.markers import marker_dtype

        return pd.api.types.pandas_dtype(marker_dtype(marker, nullable=True))
    from pavise._polars.dtypes import marker_dtype

    return marker_dtype(marker)


def is_dtype(annotation: Any) -> bool:
    """Whether ``annotation`` is a pandas or polars dtype, as a class or an instance."""
    return _is_pandas_dtype(annotation) or _is_polars_dtype(annotation)


def dtype_label(annotation: Any) -> str:
    """A dtype annotation as written: a class by its name, an instance as the library prints it."""
    return annotation.__name__ if isinstance(annotation, type) else str(annotation)


def _is_pandas_dtype(annotation: Any) -> bool:
    try:
        from pandas.api.extensions import ExtensionDtype
    except ModuleNotFoundError:
        return False
    return isinstance(annotation, ExtensionDtype) or (
        isinstance(annotation, type) and issubclass(annotation, ExtensionDtype)
    )


def _is_polars_dtype(annotation: Any) -> bool:
    try:
        import polars as pl
    except ModuleNotFoundError:
        return False
    return isinstance(annotation, pl.DataType) or (
        isinstance(annotation, type) and issubclass(annotation, pl.DataType)
    )


def _pandas_spec(annotation: Any) -> DtypeSpec | None:
    import pandas as pd

    cls = annotation if isinstance(annotation, type) else type(annotation)
    instance = None if isinstance(annotation, type) else annotation
    integers = (
        pd.Int8Dtype,
        pd.Int16Dtype,
        pd.Int32Dtype,
        pd.Int64Dtype,
        pd.UInt8Dtype,
        pd.UInt16Dtype,
        pd.UInt32Dtype,
        pd.UInt64Dtype,
    )
    if cls in integers:
        dtype = instance or cls()
        return _integer_spec(dtype, np.iinfo(dtype.numpy_dtype))
    if cls in (pd.Float32Dtype, pd.Float64Dtype):
        return DtypeSpec("float", instance or cls(), float32=cls is pd.Float32Dtype)
    if cls is pd.BooleanDtype:
        return DtypeSpec("bool", instance or cls())
    if cls is pd.StringDtype:
        return DtypeSpec("str", instance or cls())
    if cls is pd.CategoricalDtype and instance is not None and instance.categories is not None:
        return _choices_spec(instance, instance.categories.tolist())
    if cls is pd.DatetimeTZDtype and instance is not None:
        return DtypeSpec(
            "datetime", instance, time_zone=str(instance.tz), step=_step(instance.unit)
        )
    return None


def _polars_spec(annotation: Any) -> DtypeSpec | None:
    import polars as pl

    try:
        dtype = annotation() if isinstance(annotation, type) else annotation
    except TypeError:
        # Such as pl.Enum, which needs its categories
        return None
    base = dtype.base_type()
    integers = {
        pl.Int8: np.int8,
        pl.Int16: np.int16,
        pl.Int32: np.int32,
        pl.Int64: np.int64,
        pl.UInt8: np.uint8,
        pl.UInt16: np.uint16,
        pl.UInt32: np.uint32,
        pl.UInt64: np.uint64,
    }
    if base in integers:
        return _integer_spec(dtype, np.iinfo(integers[base]))
    if base in (pl.Float32, pl.Float64):
        return DtypeSpec("float", dtype, float32=base == pl.Float32)
    if base == pl.Boolean:
        return DtypeSpec("bool", dtype)
    if base == pl.String:
        return DtypeSpec("str", dtype)
    if base == pl.Categorical:
        return DtypeSpec("str", dtype)
    if base == pl.Enum:
        return _choices_spec(dtype, dtype.categories.to_list())
    if base == pl.Date:
        return DtypeSpec("date", dtype)
    if base == pl.Datetime:
        return DtypeSpec("datetime", dtype, time_zone=dtype.time_zone, step=_step(dtype.time_unit))
    if base == pl.Duration:
        return DtypeSpec("timedelta", dtype, step=_step(dtype.time_unit))
    return None


def _step(unit: str) -> int:
    """Microseconds in a time unit, or 1 for units as fine as microseconds."""
    return {"s": 1_000_000, "ms": 1_000}.get(unit, 1)


def _integer_spec(dtype: Any, info: np.iinfo) -> DtypeSpec:
    # Values are generated as int64, so UInt64 gets the non-negative int64 values
    return DtypeSpec("int", dtype, low=int(info.min), high=min(int(info.max), INT64_MAX))


def _choices_spec(dtype: Any, categories: list[Any]) -> DtypeSpec | None:
    from pavise._strategies.plan import KINDS

    kinds: set[Kind | None] = {KINDS.get(type(v)) for v in categories}
    kind = kinds.pop() if len(kinds) == 1 else None
    if kind is None:
        return None
    return DtypeSpec(kind, dtype, choices=tuple(categories))
