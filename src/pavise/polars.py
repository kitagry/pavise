"""Polars backend for type-parameterized DataFrame with Protocol-based schema validation."""

from typing import Any, Generic, Self, TypeVar

try:
    import polars as pl
except ImportError:
    raise ImportError("Polars is not installed. Install it with: pip install pavise[polars]")

from pavise._annotations import dataframe_columns, parse_annotation
from pavise._polars.coerce import coerce_dataframe, coerce_lazyframe
from pavise._polars.dtypes import dtype_for_type
from pavise._polars.nested import nested_dtype
from pavise._polars.validation import validate_dataframe, validate_lazyframe_schema
from pavise._subscript import once_per_schema, reduce_by_schema
from pavise.types import NotRequiredColumn

__all__ = ["DataFrame", "LazyFrame", "NotRequiredColumn"]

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

    def collect(self) -> "DataFrame[SchemaT_co]":  # type: ignore[override]
        """
        Collect LazyFrame into DataFrame with full validation.

        Returns:
            DataFrame[Schema] with all validators applied
        """
        df = pl.LazyFrame.collect(self)
        if self._schema is not None:
            return DataFrame[self._schema](df)
        return DataFrame(df)

    @classmethod
    def coerce(cls, data: pl.LazyFrame, *, strict: bool = False) -> Self:
        """
        Convert the columns to the schema's types, then validate the result.

        Only conversions that keep every value are made: a float column becomes int only
        if all its values are whole numbers. Columns that already have the schema's types
        are left as they are, and ``data`` is not modified.

        Args:
            data: LazyFrame to convert and validate
            strict: If True, raise error on extra columns not in schema

        Raises:
            ValidationError: If the schema check fails. A conversion that would change a value
                raises when the LazyFrame, or one built from it, is collected
        """
        if cls._schema is not None:
            data = coerce_lazyframe(data, cls._schema)
        return cls(data, strict=strict)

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
