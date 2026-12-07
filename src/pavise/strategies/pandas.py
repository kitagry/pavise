"""hypothesis strategies for pandas DataFrames of a schema."""

from collections.abc import Callable, Mapping
from typing import Any, TypeVar, cast

try:
    import hypothesis  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
except ModuleNotFoundError as e:
    raise ImportError(
        "pavise.strategies.pandas needs pandas, hypothesis and numpy. "
        "Install them with: pip install 'pavise[pandas,hypothesis]'"
    ) from e

from hypothesis.strategies import SearchStrategy

from pavise._strategies.strategy import DEFAULT_MAX_ROWS
from pavise._strategies.strategy import dataframes as _dataframes
from pavise.pandas import DataFrame

__all__ = ["dataframes"]

SchemaT = TypeVar("SchemaT")


# The schema is taken as a Callable rather than type[SchemaT]: mypy rejects a Protocol class
# where type[...] is expected (type-abstract), and schemas are mostly Protocols.
def dataframes(
    schema: Callable[..., SchemaT],
    *,
    min_rows: int = 0,
    max_rows: int = DEFAULT_MAX_ROWS,
    overrides: Mapping[str, SearchStrategy[Any]] | None = None,
) -> SearchStrategy[DataFrame[SchemaT]]:
    """A strategy for pandas DataFrames that pass validation against ``schema``.

    Each DataFrame has ``min_rows`` to ``max_rows`` rows and is returned as a validated
    ``DataFrame[schema]``. The columns are generated in bulk with numpy, and hypothesis shrinks
    a failing example to fewer rows, no nulls and no edge values.

    A column with ``Unique()``, or a unique key (``UniqueKeys`` or ``@unique``), can hold only
    as many rows as it has distinct values or combinations, so ``max_rows`` is lowered to that
    number, and a ``min_rows`` above it is rejected. ``NotRequiredColumn`` columns are sometimes
    left out, and rows that break a unique key or a DataFrame check are generated again.

    ``overrides`` maps column names to hypothesis strategies for their values. A column in it,
    or with a ``Regex`` validator, takes its values from a pool of 1 to 32 values drawn from
    the strategy (from ``hypothesis.strategies.from_regex`` for a ``Regex``). Values that the
    column's validators reject are left out of the pool, and an ``Optional`` column still gets
    nulls. Columns of types the generator does not make (list and struct columns, unions,
    ``Any`` and other dtypes) need an override, whose values they hold as they are. A
    ``Unique`` column with an override or a ``Regex`` draws a distinct value for each row, so it
    holds 100 rows at most: ``max_rows`` is lowered to 100, and a ``min_rows`` above it is
    rejected. It also holds no more rows than the distinct values the strategy gave. Rows that
    a ``Custom`` validator rejects are generated again.

    Example:
        .. code-block:: python

            from typing import Annotated, Protocol

            from hypothesis import given

            from pavise.pandas import DataFrame
            from pavise.strategies.pandas import dataframes
            from pavise.validators import Range

            class UserSchema(Protocol):
                name: str
                age: Annotated[int, Range(0, 150)]

            @given(dataframes(UserSchema, max_rows=100))
            def test_ages_are_in_range(df: DataFrame[UserSchema]) -> None:
                assert len(df) <= 100

    Raises:
        hypothesis.errors.InvalidArgument: if the row bounds or ``overrides`` are invalid, or
            the schema has a type or constraint that cannot be generated yet. Also raised while
            drawing, when an override gives a value of the wrong type or only values the
            validators reject, or a ``Custom`` validator, a unique key or a DataFrame check
            keeps rejecting generated values.
    """
    return _dataframes(
        cast(type, schema), "pandas", min_rows=min_rows, max_rows=max_rows, overrides=overrides
    )
