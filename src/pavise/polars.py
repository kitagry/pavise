"""Polars backend for type-parameterized DataFrame with Protocol-based schema validation."""

import itertools
from collections.abc import Awaitable, Callable, Generator, Iterable
from functools import partial
from typing import Any, Generic, Literal, Self, TypeVar, overload

try:
    import polars as pl
except ImportError:
    raise ImportError("Polars is not installed. Install it with: pip install pavise[polars]")

from polars.lazyframe.in_process import InProcessQuery as PolarsInProcessQuery

from pavise._annotations import Strict, dataframe_columns, is_filter, parse_annotation
from pavise._errors import ErrorCollector, hiding_values
from pavise._polars.coerce import coerce_dataframe
from pavise._polars.dtypes import dtype_for_type
from pavise._polars.nested import nested_dtype
from pavise._polars.validation import validate_dataframe, validate_lazyframe_schema
from pavise._polars.validator_impl import is_pattern
from pavise._subscript import once_per_schema, reduce_by_schema
from pavise.types import NotRequiredColumn

__all__ = [
    "DataFrame",
    "GeventDataFrameResult",
    "InProcessQuery",
    "LazyFrame",
    "NotRequiredColumn",
    "collect_all",
    "collect_all_async",
]

SchemaT_co = TypeVar("SchemaT_co", covariant=True)
T = TypeVar("T")


def _build_empty_columns(schema: type) -> dict[str, pl.Series]:
    """
    Build empty column dict from a Protocol schema.

    Used by both DataFrame.make_empty() and LazyFrame.make_empty().
    """
    columns = {}

    for col_name, column in dataframe_columns(schema).items():
        if column.nested:
            dtype = nested_dtype(parse_annotation(column.annotation, col_name, schema), col_name)
        else:
            dtype = dtype_for_type(column.base_type, col_name)
        columns[col_name] = pl.Series([], dtype=dtype)

    return columns


FrameT = TypeVar("FrameT", pl.DataFrame, pl.LazyFrame)


def _schema_columns(frame: FrameT, schema: type) -> FrameT:
    """The columns of ``frame`` that ``schema`` has, in the schema's order."""
    taken = set(frame.collect_schema().names())
    # polars has no index, so a schema's "__index__" is a column like any other
    keep = [name for name in dataframe_columns(schema) if name in taken]
    # pl.col reads a name like "^a$" or "*" as a pattern (and so does pl.nth on polars 1.0),
    # so such columns are selected under a temporary name
    temporary: dict[str, str] = {}
    for name in filter(is_pattern, keep):
        temporary[name] = next(t for i in itertools.count() if (t := f"__pavise_{i}") not in taken)
        taken.add(temporary[name])
    if not temporary:
        return frame.select([pl.col(n) for n in keep])
    selected = frame.rename(temporary).select([pl.col(temporary.get(n, n)) for n in keep])
    return selected.rename({t: name for name, t in temporary.items()})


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

    def __init__(
        self,
        data: Any,
        *args: Any,
        strict: Strict = False,
        fail_fast: bool = True,
        **kwargs: Any,
    ):
        """
        Initialize DataFrame with optional schema validation.

        Args:
            data: Data to create DataFrame from (pl.DataFrame or dict/list)
            *args: Additional arguments passed to pl.DataFrame
            strict: If True, raise error on extra columns not in schema. If "filter", drop
                them and order the columns as the schema does
            fail_fast: If False, check everything and raise every error together
            **kwargs: Additional keyword arguments passed to pl.DataFrame

        Raises:
            ValidationError: If validation fails
            ValidationErrorGroup: With every error, if validation fails and fail_fast is False
        """
        if is_filter(strict) and self._schema is not None:
            data = _schema_columns(pl.DataFrame(data, *args, **kwargs), self._schema)
            args, kwargs, strict = (), {}, False
        pl.DataFrame.__init__(self, data, *args, **kwargs)
        if self._schema is not None:
            with hiding_values(self._schema):
                validate_dataframe(self, self._schema, bool(strict), ErrorCollector(fail_fast))

    def __reduce_ex__(self, protocol: Any) -> Any:
        """Pickle a DataFrame[Schema] instance as DataFrame and the schema."""
        return reduce_by_schema(self, DataFrame, super().__reduce_ex__(protocol))

    @classmethod
    def coerce(cls, data: pl.DataFrame, *, strict: Strict = False, fail_fast: bool = True) -> Self:
        """
        Convert the columns to the schema's types, then validate the result.

        Only conversions that keep every value are made: a float column becomes int only
        if all its values are whole numbers. Columns that already have the schema's types
        are left as they are, and ``data`` is not modified.

        Args:
            data: DataFrame to convert and validate
            strict: If True, raise error on extra columns not in schema. If "filter", drop
                them before converting and order the columns as the schema does
            fail_fast: If False, convert and check everything and raise every error together

        Raises:
            ValidationError: If a conversion would change a value, or validation fails
            ValidationErrorGroup: With every error, if either fails and fail_fast is False
        """
        if is_filter(strict) and cls._schema is not None:
            data, strict = _schema_columns(data, cls._schema), False
        if cls._schema is not None:
            errors = ErrorCollector(fail_fast)
            with hiding_values(cls._schema):
                data = coerce_dataframe(data, cls._schema, errors)
                if errors.errors:
                    # Raises with the errors of the other columns too, leaving out the columns
                    # that failed to convert, which would only fail the type check again
                    validate_dataframe(data, cls._schema, bool(strict), errors)
        return cls(data, strict=strict, fail_fast=fail_fast)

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


def _validated_dataframe(
    df: pl.DataFrame, schema: type | None, fail_fast: bool = True
) -> DataFrame[Any]:
    if schema is not None:
        return DataFrame[schema](df, fail_fast=fail_fast)
    return DataFrame(df)


class InProcessQuery(Generic[SchemaT_co]):
    """
    A query running in the background, returned by LazyFrame.collect(background=True).

    It wraps polars' InProcessQuery and validates the result against the schema
    when the result is fetched.
    """

    def __init__(self, query: PolarsInProcessQuery, schema: type | None, fail_fast: bool = True):
        self._query = query
        self._schema = schema
        self._fail_fast = fail_fast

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
        return _validated_dataframe(df, self._schema, self._fail_fast)

    def fetch_blocking(self) -> "DataFrame[SchemaT_co]":
        """
        Wait for the query to finish and fetch the result.

        Returns:
            DataFrame[Schema] with all validators applied

        Raises:
            ValidationError: If the result fails validation
        """
        return _validated_dataframe(self._query.fetch_blocking(), self._schema, self._fail_fast)


class _ValidatedAwaitable(Awaitable[T]):
    # A class rather than a coroutine, so that a result nobody awaits does not warn,
    # like the awaitable polars returns
    def __init__(self, result: Awaitable[Any], validate: Callable[[Any], T]):
        self._result = result
        self._validate = validate

    def __await__(self) -> Generator[Any, None, T]:
        collected = yield from self._result.__await__()
        return self._validate(collected)


class GeventDataFrameResult(Generic[T]):
    """
    The result of LazyFrame.collect_async(gevent=True) and collect_all_async(gevent=True).

    It wraps the result polars returns and validates the collected data against the
    schema when it is taken with get().
    """

    def __init__(self, result: Any, validate: Callable[[Any], T]):
        self._result = result
        self._validate = validate

    def get(self, block: bool = True, timeout: float | None = None) -> T:
        """
        Get the collected data.

        Args:
            block: If True, wait until the data is collected
            timeout: Seconds to wait when block is True

        Returns:
            The collected data with all validators applied

        Raises:
            ValidationError: If the result fails validation
        """
        return self._validate(self._result.get(block=block, timeout=timeout))


def _validated_async(
    result: Any, gevent: bool, validate: Callable[[Any], T]
) -> Awaitable[T] | GeventDataFrameResult[T]:
    if gevent:
        return GeventDataFrameResult(result, validate)
    return _ValidatedAwaitable(result, validate)


class LazyFrame(pl.LazyFrame, Generic[SchemaT_co]):
    """
    Type-parameterized LazyFrame with runtime schema validation for Polars.

    Schema validation happens at construction time using collect_schema().
    Value-based validators (Range, Unique, etc.) are only checked on collect().
    """

    _schema: type | None = None
    # A class attribute too, since polars creates instances without calling __init__
    _fail_fast: bool = True

    @once_per_schema
    def __class_getitem__(cls, schema: type):
        """Create the LazyFrame class that validates against the schema."""

        class TypedLazyFrame(LazyFrame):
            _schema = schema

        return TypedLazyFrame

    def __init__(self, data: pl.LazyFrame, strict: Strict = False, fail_fast: bool = True):
        """
        Initialize LazyFrame with schema validation.

        Args:
            data: Polars LazyFrame to wrap
            strict: If True, raise error on extra columns not in schema. If "filter", add a
                selection of the schema's columns, in its order, to the query
            fail_fast: If False, check everything and raise every error together, both
                here and when the LazyFrame is collected

        Raises:
            ValidationError: If the columns or their types do not match the schema
            ValidationErrorGroup: With every error, if validation fails and fail_fast is False
        """
        if is_filter(strict) and self._schema is not None:
            data, strict = _schema_columns(data, self._schema), False
        self._ldf = data._ldf
        self._fail_fast = fail_fast
        if self._schema is not None:
            with hiding_values(self._schema):
                validate_lazyframe_schema(
                    self, self._schema, bool(strict), ErrorCollector(fail_fast)
                )

    def __reduce_ex__(self, protocol: Any) -> Any:
        """Pickle a LazyFrame[Schema] instance as LazyFrame and the schema."""
        return reduce_by_schema(self, LazyFrame, super().__reduce_ex__(protocol))

    def __getstate__(self) -> Any:
        state = super().__getstate__()
        # polars' state is the query alone; a default LazyFrame keeps it so, as it was
        return state if self._fail_fast else (state, self._fail_fast)

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, tuple):
            state, self._fail_fast = state
        super().__setstate__(state)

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
        cloned._fail_fast = self._fail_fast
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
            return InProcessQuery(query, self._schema, self._fail_fast)
        return _validated_dataframe(
            pl.LazyFrame.collect(self, **kwargs), self._schema, self._fail_fast
        )

    @overload
    def collect_async(
        self, *, gevent: Literal[False] = False, **kwargs: Any
    ) -> "Awaitable[DataFrame[SchemaT_co]]": ...

    @overload
    def collect_async(
        self, *, gevent: Literal[True], **kwargs: Any
    ) -> "GeventDataFrameResult[DataFrame[SchemaT_co]]": ...

    def collect_async(
        self, *, gevent: bool = False, **kwargs: Any
    ) -> "Awaitable[DataFrame[SchemaT_co]] | GeventDataFrameResult[DataFrame[SchemaT_co]]":
        """
        Collect LazyFrame asynchronously in a thread pool, with full validation.

        Args:
            gevent: If True, return a GeventDataFrameResult instead of an awaitable
            **kwargs: Other arguments of pl.LazyFrame.collect_async, such as engine

        Returns:
            An awaitable of DataFrame[Schema], or GeventDataFrameResult[DataFrame[Schema]]
            if gevent is True. The result is validated when it is awaited or taken with get().
        """
        return _validated_async(
            pl.LazyFrame.collect_async(self, gevent=gevent, **kwargs),
            gevent,
            partial(_validated_dataframe, schema=self._schema, fail_fast=self._fail_fast),
        )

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
            return _validated_dataframe(df, self._schema, self._fail_fast), timings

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


def _collected_validator(
    lazy_frames: list[pl.LazyFrame],
) -> Callable[[list[pl.DataFrame]], list[pl.DataFrame]]:
    # Keep only the schemas, not the LazyFrames, so that a pending async result does
    # not keep the inputs' data alive
    validators: list[Callable[[pl.DataFrame], pl.DataFrame] | None] = [
        (
            partial(_validated_dataframe, schema=lf._schema, fail_fast=lf._fail_fast)
            if isinstance(lf, LazyFrame)
            else None
        )
        for lf in lazy_frames
    ]

    def validate(dfs: list[pl.DataFrame]) -> list[pl.DataFrame]:
        return [
            df if validator is None else validator(df)
            for validator, df in zip(validators, dfs, strict=True)
        ]

    return validate


@overload
def collect_all(
    lazy_frames: Iterable[pl.LazyFrame], *, lazy: Literal[False] = False, **kwargs: Any
) -> list[pl.DataFrame]: ...


@overload
def collect_all(
    lazy_frames: Iterable[pl.LazyFrame], *, lazy: Literal[True], **kwargs: Any
) -> pl.LazyFrame: ...


def collect_all(
    lazy_frames: Iterable[pl.LazyFrame], **kwargs: Any
) -> list[pl.DataFrame] | pl.LazyFrame:
    """
    Collect multiple LazyFrames at the same time, like pl.collect_all, with full validation.

    The results of LazyFrame[Schema] inputs are validated and returned as
    DataFrame[Schema]. The results of other LazyFrames are returned as they are.

    Args:
        lazy_frames: LazyFrames to collect
        **kwargs: Arguments of pl.collect_all, such as engine and optimizations

    Returns:
        The collected DataFrames in the order of lazy_frames, or the LazyFrame
        pl.collect_all returns if lazy is True, which is not validated

    Raises:
        ValidationError: If a result fails validation
    """
    lazy_frames = list(lazy_frames)
    result = pl.collect_all(lazy_frames, **kwargs)
    if isinstance(result, pl.LazyFrame):
        return result
    return _collected_validator(lazy_frames)(result)


@overload
def collect_all_async(
    lazy_frames: Iterable[pl.LazyFrame], *, gevent: Literal[False] = False, **kwargs: Any
) -> Awaitable[list[pl.DataFrame]]: ...


@overload
def collect_all_async(
    lazy_frames: Iterable[pl.LazyFrame], *, gevent: Literal[True], **kwargs: Any
) -> GeventDataFrameResult[list[pl.DataFrame]]: ...


def collect_all_async(
    lazy_frames: Iterable[pl.LazyFrame], *, gevent: bool = False, **kwargs: Any
) -> Awaitable[list[pl.DataFrame]] | GeventDataFrameResult[list[pl.DataFrame]]:
    """
    Collect multiple LazyFrames asynchronously in a thread pool, with full validation.

    The results of LazyFrame[Schema] inputs are validated and returned as
    DataFrame[Schema]. The results of other LazyFrames are returned as they are.

    Args:
        lazy_frames: LazyFrames to collect
        gevent: If True, return a GeventDataFrameResult instead of an awaitable
        **kwargs: Other arguments of pl.collect_all_async, such as engine

    Returns:
        An awaitable of the collected DataFrames in the order of lazy_frames, or
        GeventDataFrameResult if gevent is True. The results are validated when they
        are awaited or taken with get().
    """
    lazy_frames = list(lazy_frames)
    return _validated_async(
        pl.collect_all_async(lazy_frames, gevent=gevent, **kwargs),
        gevent,
        _collected_validator(lazy_frames),
    )
