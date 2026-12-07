"""hypothesis strategies for polars DataFrames of a schema."""

from typing import TypeVar

try:
    import hypothesis  # noqa: F401
    import numpy  # noqa: F401
    import polars  # noqa: F401
except ImportError as e:
    raise ImportError(
        "pavise.strategies.polars needs polars, hypothesis and numpy. "
        "Install them with: pip install 'pavise[polars,hypothesis]'"
    ) from e

from hypothesis.strategies import SearchStrategy

from pavise._strategies.strategy import DEFAULT_MAX_ROWS
from pavise._strategies.strategy import dataframes as _dataframes
from pavise.polars import DataFrame

__all__ = ["dataframes"]

SchemaT = TypeVar("SchemaT")


def dataframes(
    schema: type[SchemaT], *, min_rows: int = 0, max_rows: int = DEFAULT_MAX_ROWS
) -> SearchStrategy[DataFrame[SchemaT]]:
    """A strategy for polars DataFrames that pass validation against ``schema``.

    Each DataFrame has ``min_rows`` to ``max_rows`` rows and is returned as a validated
    ``DataFrame[schema]``. The columns are generated in bulk with numpy, and hypothesis shrinks
    a failing example to fewer rows, no nulls and no edge values.

    A column with ``Unique()`` can hold only as many rows as it has distinct values, so
    ``max_rows`` is lowered to that number, and a ``min_rows`` above it is rejected.

    Example:
        .. code-block:: python

            from hypothesis import given

            @given(dataframes(UserSchema, max_rows=100))
            def test_count_adults(df: DataFrame[UserSchema]) -> None:
                assert 0 <= count_adults(df) <= len(df)

    Raises:
        hypothesis.errors.InvalidArgument: if the row bounds are invalid, or the schema has a
            type or constraint that cannot be generated yet
    """
    return _dataframes(schema, "polars", min_rows=min_rows, max_rows=max_rows)
