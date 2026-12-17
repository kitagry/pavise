"""Pandas backend for type-parameterized DataFrame with Protocol-based schema validation."""

from typing import (
    Any,
    Generic,
    Literal,
    Self,
    TypeVar,
    get_args,
    get_origin,
)

import pandas as pd

from pavise._annotations import Strict, column_names, is_filter
from pavise._errors import ErrorCollector, dtype_class_error, hiding_values
from pavise._pandas.coerce import coerce_dataframe
from pavise._pandas.validation import (
    INDEX_COLUMN_NAME,
    INDEX_LABEL,
    index_level_label,
    validate_dataframe,
)
from pavise._subscript import once_per_schema, reduce_by_schema
from pavise.types import NotRequiredColumn

__all__ = ["DataFrame", "NotRequiredColumn"]

SchemaT_co = TypeVar("SchemaT_co", covariant=True)


def _get_dtype_for_type(
    base_type: type, column: str, label: str | None = None
) -> str | pd.api.extensions.ExtensionDtype:
    """
    Get pandas dtype for a given Python type.

    Args:
        base_type: Python type (int, str, float, bool, datetime, date, timedelta)
        column: the column, for the error if the dtype cannot be created
        label: how the error names the column, for the index

    Returns:
        String representation of pandas dtype
    """
    from pavise._pandas.validation import TYPE_TO_DTYPE

    if isinstance(base_type, pd.api.extensions.ExtensionDtype):
        return base_type
    if isinstance(base_type, type) and issubclass(base_type, pd.api.extensions.ExtensionDtype):
        try:
            return base_type()
        except TypeError:
            # Such as DatetimeTZDtype, ArrowDtype and PeriodDtype, which need a time zone, an
            # Arrow type or a frequency that the class alone does not tell
            raise dtype_class_error(base_type, column, label) from None

    return TYPE_TO_DTYPE.get(base_type, "object")


def _schema_columns(df: pd.DataFrame, schema: type) -> pd.DataFrame:
    """The columns of ``df`` that ``schema`` has, in the schema's order."""
    keep = [name for name in column_names(schema) if name in df.columns]
    # Selecting copies every column on pandas without copy-on-write
    return df if keep == list(df.columns) else df.loc[:, keep]


class DataFrame(pd.DataFrame, Generic[SchemaT_co]):
    """
    Type-parameterized DataFrame with runtime validation for pandas.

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

    def __new__(
        cls,
        data: Any = None,
        *args: Any,
        strict: Strict = False,
        fail_fast: bool = True,
        **kwargs: Any,
    ):
        """Create a new DataFrame instance."""
        return super().__new__(cls)

    def __init__(
        self,
        data: Any = None,
        *args: Any,
        strict: Strict = False,
        fail_fast: bool = True,
        **kwargs: Any,
    ) -> None:
        """
        Initialize DataFrame with optional schema validation.

        Args:
            data: Data to create DataFrame from
            *args: Additional arguments passed to pd.DataFrame
            strict: If True, raise error on extra columns not in schema. If "filter", drop
                them and order the columns as the schema does
            fail_fast: If False, check everything and raise every error together
            **kwargs: Additional keyword arguments passed to pd.DataFrame

        Raises:
            ValidationError: If validation fails
            ValidationErrorGroup: With every error, if validation fails and fail_fast is False
        """
        if is_filter(strict) and self._schema is not None:
            data = _schema_columns(pd.DataFrame(data, *args, **kwargs), self._schema)
            args, kwargs, strict = (), {}, False
        pd.DataFrame.__init__(self, data, *args, **kwargs)
        if self._schema is not None:
            with hiding_values(self._schema, INDEX_COLUMN_NAME):
                validate_dataframe(self, self._schema, bool(strict), ErrorCollector(fail_fast))

    def __reduce_ex__(self, protocol: Any) -> Any:
        """Pickle a DataFrame[Schema] instance as DataFrame and the schema."""
        return reduce_by_schema(self, DataFrame, super().__reduce_ex__(protocol))

    @classmethod
    def coerce(cls, data: pd.DataFrame, *, strict: Strict = False, fail_fast: bool = True) -> Self:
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
            with hiding_values(cls._schema, INDEX_COLUMN_NAME):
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

        from pavise._annotations import dataframe_columns, parse_annotation
        from pavise._pandas.nested import nested_dtype
        from pavise._pandas.validation import _extract_index_name_type_and_validators

        columns = {}
        index_name = None
        index_base_type = None

        for col_name, column in dataframe_columns(cls._schema).items():
            if col_name == INDEX_COLUMN_NAME:
                # Extract index name from schema
                index_base_type, index_name, _validators, _is_optional = (
                    _extract_index_name_type_and_validators(column.annotation)
                )
                continue

            base_type = column.base_type
            if column.nested:
                nested = nested_dtype(parse_annotation(column.annotation, col_name, cls._schema))
                columns[col_name] = pd.Series([], dtype=nested)
                continue

            # Handle Union types (represented as tuple) - use first type
            if isinstance(base_type, tuple):
                base_type = base_type[0]

            if get_origin(base_type) is Literal:
                literal_values = get_args(base_type)
                if literal_values:
                    first_value = literal_values[0]
                    base_type = type(first_value)

            dtype = _get_dtype_for_type(base_type, col_name)
            columns[col_name] = pd.Series([], dtype=dtype)

        # Create pandas DataFrame first, set the index, then convert to typed DataFrame
        raw_df = pd.DataFrame(columns)
        if get_origin(index_base_type) is tuple:
            # MultiIndex, named or not: create empty MultiIndex with the levels' dtypes
            level_types = get_args(index_base_type)
            names = list(index_name) if isinstance(index_name, tuple) else None
            level_names = names or []
            level_arrays = [
                pd.array(
                    [],
                    dtype=_get_dtype_for_type(
                        level_type,
                        INDEX_COLUMN_NAME,
                        index_level_label(i, level_names[i] if i < len(level_names) else None),
                    ),
                )
                for i, level_type in enumerate(level_types)
            ]
            raw_df.index = pd.MultiIndex.from_arrays(level_arrays, names=names)
        elif index_base_type is not None:
            dtype = _get_dtype_for_type(index_base_type, INDEX_COLUMN_NAME, INDEX_LABEL)
            raw_df.index = pd.Index([], dtype=dtype, name=index_name)
        return cls(raw_df)
