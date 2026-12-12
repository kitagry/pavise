"""Polars backend for type-parameterized DataFrame with Protocol-based schema validation."""

from collections.abc import Awaitable, Generator
from typing import Any, Generic, Literal, Self, TypeVar, overload

try:
    import polars as pl
except ImportError:
    raise ImportError("Polars is not installed. Install it with: pip install pavise[polars]")

from polars.lazyframe.in_process import InProcessQuery as PolarsInProcessQuery

from pavise._annotations import dataframe_columns, parse_annotation
from pavise._polars.coerce import coerce_dataframe
from pavise._polars.dtypes import dtype_for_type
from pavise._polars.nested import nested_dtype
from pavise._polars.validation import validate_dataframe, validate_lazyframe_schema
from pavise._subscript import once_per_schema, reduce_by_schema
from pavise.types import NotRequiredColumn

__all__ = ["DataFrame", "GeventDataFrameResult", "InProcessQuery", "LazyFrame", "NotRequiredColumn"]

SchemaT_co = TypeVar("SchemaT_co", covariant=True)


def _build_empty_columns(schema: type) -> dict[str, pl.Series]:
    """
    Build empty column dict from a Protocol schema.

    Used by both DataFrame.make_empty() and LazyFrame.make_empty().
    """
    columns = {}

    for col_name, column in dataframe_columns(schema).items():
        if column.nested:
            dtype = nested_dtype(parse_annotation(column.annotation, col_name, schema))
        else:
            dtype = dtype_for_type(column.base_type)
        columns[col_name] = pl.Series([], dtype=dtype)

    return columns


class DataFrame(pl.DataFrame, Generic[SchemaT_co]):
    """
    Type-parameterized DataFrame with runtime validation for Polars.

    Usage::

        # Static type checking only
        def process(df: DataFrame[UserSchema]) -> DataFrame[UserSchema]:
            return df

        # Runtime validation
        validated = DataFrame[UserSchema](raw_df)

    The type parameter is covariant, allowing structural subtyping.
    DataFrame[ChildSchema] is compatible with DataFrame[ParentSchema]
    when ChildSchema has all columns of ParentSchema.
    """

    _schema: type | None = None

    @once_per_schema
    def __class_getitem__(cls, schema: type):
        """Create the DataFrame class that validates against the schema."""

        class TypedDataFrame(DataFrame):
            _schema = schema

        return TypedDataFrame

    def __init__(self, data: Any, *args: Any, strict: bool = False, **kwargs: Any):
        """
        Initialize DataFrame with optional schema validation.

        Args:
            data: Data to create DataFrame from (pl.DataFrame or dict/list)
            *args: Additional arguments passed to pl.DataFrame
            strict: If True, raise error on extra columns not in schema
            **kwargs: Additional keyword arguments passed to pl.DataFrame

        Raises:
            ValueError: If required column is missing
            TypeError: If column has wrong type
        """
        pl.DataFrame.__init__(self, data, *args, **kwargs)
        if self._schema is not None:
            validate_dataframe(self, self._schema, strict=strict)

    def __reduce_ex__(self, protocol: Any) -> Any:
        """Pickle a DataFrame[Schema] instance as DataFrame and the schema."""
        return reduce_by_schema(self, DataFrame, super().__reduce_ex__(protocol))

    @classmethod
    def coerce(cls, data: pl.DataFrame, *, strict: bool = False) -> Self:
        """
        Convert the columns to the schema's types, then validate the result.

        Only conversions that keep every value are made: a float column becomes int only
        if all its values are whole numbers. Columns that already have the schema's types
        are left as they are, and ``data`` is not modified.

        Args:
            data: DataFrame to convert and validate
            strict: If True, raise error on extra columns not in schema

        Raises:
            ValidationError: If a conversion would change a value, or validation fails
        """
        if cls._schema is not None:
            data = coerce_dataframe(data, cls._schema)
        return cls(data, strict=strict)

    @classmethod
    def make_empty(cls) -> "DataFrame[SchemaT_co]":
        """
        Create an empty DataFrame with columns from the schema.

        Returns:
            DataFrame: Empty DataFrame with correct column types
        """
        if cls._schema is None:
            return cls({})

        return cls(_build_empty_columns(cls._schema))


def _validated_dataframe(df: pl.DataFrame, schema: type | None) -> DataFrame[Any]:
    if schema is not None:
        return DataFrame[schema](df)
    return DataFrame(df)


class InProcessQuery(Generic[SchemaT_co]):
    """
    A query running in the background, returned by LazyFrame.collect(background=True).

    It wraps polars' InProcessQuery and validates the result against the schema
    when the result is fetched.
    """

    def __init__(self, query: PolarsInProcessQuery, schema: type | None):
        self._query = query
        self._schema = schema

    def cancel(self) -> None:
        """Cancel the query at earliest convenience."""
        self._query.cancel()

    def fetch(self) -> "DataFrame[SchemaT_co] | None":
        """
        Fetch the result if the query is done.

        Returns:
            DataFrame[Schema] with all validators applied, or None if the query is not done

        Raises:
            ValidationError: If the result fails validation
        """
        df = self._query.fetch()
        if df is None:
            return None
        return _validated_dataframe(df, self._schema)

    def fetch_blocking(self) -> "DataFrame[SchemaT_co]":
        """
        Wait for the query to finish and fetch the result.

        Returns:
            DataFrame[Schema] with all validators applied

        Raises:
            ValidationError: If the result fails validation
        """
        return _validated_dataframe(self._query.fetch_blocking(), self._schema)


class _ValidatedAwaitable(Awaitable["DataFrame[SchemaT_co]"]):
    # A class rather than a coroutine, so that a result nobody awaits does not warn,
    # like the awaitable polars returns
    def __init__(self, result: Awaitable[pl.DataFrame], schema: type | None):
        self._result = result
        self._schema = schema

    def __await__(self) -> Generator[Any, None, "DataFrame[SchemaT_co]"]:
        df = yield from self._result.__await__()
        return _validated_dataframe(df, self._schema)


class GeventDataFrameResult(Generic[SchemaT_co]):
    """
    The result of LazyFrame.collect_async(gevent=True).

    It wraps the result polars returns and validates the DataFrame against the schema
    when it is taken with get().
    """

    def __init__(self, result: Any, schema: type | None):
        self._result = result
        self._schema = schema

    def get(self, block: bool = True, timeout: float | None = None) -> "DataFrame[SchemaT_co]":
        """
        Get the collected DataFrame.

        Args:
            block: If True, wait until the DataFrame is collected
            timeout: Seconds to wait when block is True

        Returns:
            DataFrame[Schema] with all validators applied

        Raises:
            ValidationError: If the result fails validation
        """
        df = self._result.get(block=block, timeout=timeout)
        return _validated_dataframe(df, self._schema)


class LazyFrame(pl.LazyFrame, Generic[SchemaT_co]):
    """
    Type-parameterized LazyFrame with runtime schema validation for Polars.

    Schema validation happens at construction time using collect_schema().
    Value-based validators (Range, Unique, etc.) are only checked on collect().
    """

    _schema: type | None = None

    @once_per_schema
    def __class_getitem__(cls, schema: type):
        """Create the LazyFrame class that validates against the schema."""

        class TypedLazyFrame(LazyFrame):
            _schema = schema

        return TypedLazyFrame

    def __init__(self, data: pl.LazyFrame, strict: bool = False):
        """
        Initialize LazyFrame with schema validation.

        Args:
            data: Polars LazyFrame to wrap
            strict: If True, raise error on extra columns not in schema
        """
        self._ldf = data._ldf
        if self._schema is not None:
            validate_lazyframe_schema(self, self._schema, strict=strict)

    def __reduce_ex__(self, protocol: Any) -> Any:
        """Pickle a LazyFrame[Schema] instance as LazyFrame and the schema."""
        return reduce_by_schema(self, LazyFrame, super().__reduce_ex__(protocol))

    @classmethod
    def _from_pyldf(cls, ldf: Any) -> pl.LazyFrame:
        # polars builds the result of select, filter and the like with cls._from_pyldf.
        # Those can change the columns, so they return a plain LazyFrame that collect()
        # does not validate against the schema.
        return pl.LazyFrame._from_pyldf(ldf)

    def clone(self) -> Self:
        """Copy this LazyFrame into the same class, without validating it again."""
        cloned = object.__new__(type(self))
        cloned._ldf = self._ldf.clone()
        return cloned

    @overload
    def collect(
        self, *, background: Literal[False] = False, **kwargs: Any
    ) -> "DataFrame[SchemaT_co]": ...

    @overload
    def collect(
        self, *, background: Literal[True], **kwargs: Any
    ) -> "InProcessQuery[SchemaT_co]": ...

    def collect(
        self, *, background: bool = False, **kwargs: Any
    ) -> "DataFrame[SchemaT_co] | InProcessQuery[SchemaT_co]":
        """
        Collect LazyFrame into DataFrame with full validation.

        Args:
            background: If True, run the query in the background and return an
                InProcessQuery that validates the result when it is fetched
            **kwargs: Other arguments of pl.LazyFrame.collect, such as engine and optimizations

        Returns:
            DataFrame[Schema] with all validators applied, or InProcessQuery[Schema]
            if background is True
        """
        if background:
            query = pl.LazyFrame.collect(self, background=True, **kwargs)
            return InProcessQuery(query, self._schema)
        return _validated_dataframe(pl.LazyFrame.collect(self, **kwargs), self._schema)

    @overload
    def collect_async(
        self, *, gevent: Literal[False] = False, **kwargs: Any
    ) -> "Awaitable[DataFrame[SchemaT_co]]": ...

    @overload
    def collect_async(
        self, *, gevent: Literal[True], **kwargs: Any
    ) -> "GeventDataFrameResult[SchemaT_co]": ...

    def collect_async(
        self, *, gevent: bool = False, **kwargs: Any
    ) -> "Awaitable[DataFrame[SchemaT_co]] | GeventDataFrameResult[SchemaT_co]":
        """
        Collect LazyFrame asynchronously in a thread pool, with full validation.

        Args:
            gevent: If True, return a GeventDataFrameResult instead of an awaitable
            **kwargs: Other arguments of pl.LazyFrame.collect_async, such as engine

        Returns:
            An awaitable of DataFrame[Schema], or GeventDataFrameResult[Schema] if gevent
            is True. The result is validated when it is awaited or taken with get().
        """
        if gevent:
            result = pl.LazyFrame.collect_async(self, gevent=True, **kwargs)
            return GeventDataFrameResult(result, self._schema)
        return _ValidatedAwaitable(pl.LazyFrame.collect_async(self, **kwargs), self._schema)

    # Defined only when polars has it, so that LazyFrame[S] has no profile on polars 2.0
    # either, instead of one that fails with a confusing AttributeError
    if hasattr(pl.LazyFrame, "profile"):

        def profile(self, **kwargs: Any) -> "tuple[DataFrame[SchemaT_co], pl.DataFrame]":
            """
            Collect LazyFrame with full validation, and time each node of the query.

            Only polars < 2.0 has pl.LazyFrame.profile.

            Args:
                **kwargs: Arguments of pl.LazyFrame.profile

            Returns:
                DataFrame[Schema] with all validators applied, and the timings DataFrame
            """
            df, timings = pl.LazyFrame.profile(self, **kwargs)  # type: ignore[attr-defined]
            return _validated_dataframe(df, self._schema), timings

    @classmethod
    def make_empty(cls) -> "LazyFrame[SchemaT_co]":
        """
        Create an empty LazyFrame with columns from the schema.

        Returns:
            LazyFrame: Empty LazyFrame with correct column types
        """
        if cls._schema is None:
            return cls(pl.LazyFrame({}))

        return cls(pl.DataFrame(_build_empty_columns(cls._schema)).lazy())
