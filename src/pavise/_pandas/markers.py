"""The dtypes the integer width and time zone markers accept and build on pandas."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pavise._annotations import DtypeMarker
from pavise.types import Aware, Bits


def marker_fits(marker: DtypeMarker, dtype: Any) -> bool:
    """Whether ``dtype``, already of the marker's type (int or datetime), fits the marker."""
    arrow_type = getattr(dtype, "pyarrow_dtype", None)
    if isinstance(marker, Bits):
        if arrow_type is not None:
            import pyarrow as pa

            return pa.types.is_signed_integer(arrow_type) and arrow_type.bit_width == marker.bits
        if isinstance(dtype, pd.SparseDtype):
            dtype = dtype.subtype
        numpy_dtype = np.dtype(getattr(dtype, "numpy_dtype", dtype))
        return numpy_dtype.kind == "i" and numpy_dtype.itemsize * 8 == marker.bits
    time_zone = arrow_type.tz if arrow_type is not None else getattr(dtype, "tz", None)
    return (time_zone is not None) == isinstance(marker, Aware)


def marker_dtype(marker: DtypeMarker, nullable: bool) -> str:
    """The dtype a column of the marker is built in, as TYPE_TO_DTYPE gives for its type."""
    if isinstance(marker, Bits):
        return f"Int{marker.bits}" if nullable else f"int{marker.bits}"
    # A time zone of its own would be guessed; UTC is the one without offsets
    return "datetime64[ns, UTC]" if isinstance(marker, Aware) else "datetime64[ns]"
