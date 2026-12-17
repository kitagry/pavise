"""Common validation functions for Polars DataFrame schema checking."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Hashable, Mapping
from typing import (
    Any,
    Literal,
    get_args,
    get_origin,
)

try:
    import polars as pl
except ImportError:
    raise ImportError("Polars is not installed. Install it with: pip install pavise[polars]")

from pavise._annotations import (
    DtypeMarker,
    SchemaColumn,
    dataframe_columns,
    literal_types,
    marked_type_name,
    nested_column_field,
)
from pavise._errors import ErrorCollector, strict_error
from pavise._polars.dtypes import (
    TYPE_CHECKERS,
    TypeChecker,
    declared_dtype,
    dtype_name,
    dtype_passes,
    is_dtype_annotation,
    marker_fits,
    type_names,
)
from pavise._polars.nested import check_nested_dtype, check_nested_values
from pavise._polars.validator_impl import (
    BOUND_VALIDATORS,
    FALLBACK_ERRORS,
    MAX_SAMPLE_SIZE,
    apply_validator,
    column_values,
    comparable_columns,
    get_invalid_samples,
    invalid_values,
    is_in_expr,
    is_in_values,
    is_pattern,
    passing_expr,
    require_orderable_dtype,
)
from pavise.checks import DataFrameCheck, UniqueCheck, check_key_columns, get_dataframe_checks
from pavise.exceptions import ValidationError

# Below this many rows the in-memory engine finishes before the streaming one starts up
_STREAMING_MIN_ROWS = 50_000
# Only since polars 2.0 does a lazy query run on the streaming engine, which spreads one
# expression over all cores; before, it runs on the same engine as DataFrame.select.
_LAZY_IS_STREAMING = int(pl.__version__.split(".")[0]) >= 2

# Identifies a check that can be batched: (column, validator index), (column, "literal") or
# (None, index into the DataFrame checks)
_CheckKey = tuple[Hashable, Hashable]
_BatchPlan = list[tuple[_CheckKey, pl.Expr]]

# Building the expressions costs more than evaluating them on a small DataFrame, so they are
# kept per schema and per dtypes of its columns.
_BATCH_PLANS: weakref.WeakKeyDictionary[type, dict[tuple[Any, ...], _BatchPlan]] = (
    weakref.WeakKeyDictionary()
)
# Dtypes such as Datetime time zones, Decimal precisions and Enum categories can vary from
# frame to frame without end, so a long-lived schema must not keep a plan for each forever.
_MAX_PLANS_PER_SCHEMA = 32


def validate_dataframe(
    df: pl.DataFrame, schema: type, strict: bool = False, errors: ErrorCollector | None = None
) -> None:
    """
    Validate that a Polars DataFrame conforms to a Protocol schema.

    Args:
        df: Polars DataFrame to validate
        schema: Protocol type defining the expected schema
        strict: If True, raise error on extra columns not in schema
        errors: Errors found so far, such as columns that failed to convert, and whether to
            fail fast; failing fast without earlier errors if None

    Raises:
        ValidationError: The first error when failing fast
        ValidationErrorGroup: Every error when not failing fast
    """
    if errors is None:
        errors = ErrorCollector()
    expected_cols = dataframe_columns(schema)
    check_key_columns(schema, expected_cols)
    dataframe_checks = get_dataframe_checks(schema)
    passed = _batch_passed(df, _batch_plan(df, schema, expected_cols, dataframe_checks))

    for col_name, column in expected_cols.items():
        if column.missing_ok and col_name not in df.columns:
            continue
        if col_name in errors.failed_columns:
            continue
        with errors.check(col_name):
            _check_column_exists(df, col_name)
            _check_column_type(df, col_name, column, schema, strict, passed, errors)

    schema_cols = [c for c in expected_cols if c in df.columns]
    if strict:
        extra_cols = set(df.columns) - set(schema_cols)
        if extra_cols:
            with errors.check():
                raise strict_error(extra_cols)

    for i, check in enumerate(dataframe_checks):
        if isinstance(check, UniqueCheck):
            # Keys are compared by value, which is only meaningful in columns of their type
            if (None, i) not in passed and errors.failed_columns.isdisjoint(check.columns):
                with errors.check():
                    _run_unique_check(df, check)
        # A check function may read any column, so it runs only when they all passed
        elif not errors.failed_columns:
            with errors.check():
                _run_dataframe_check(df, check, schema_cols)

    errors.raise_errors()


def _batch_passed(df: pl.DataFrame, plan: _BatchPlan) -> frozenset[_CheckKey]:
    """
    Evaluate the batched checks in one query and return the ones that pass.

    The rest run on their own as before, which reports exactly the error they always did, so
    any failure here only means falling back to that.
    """
    if not plan:
        return frozenset()
    exprs = [expr for _, expr in plan]
    try:
        if _LAZY_IS_STREAMING and df.height >= _STREAMING_MIN_ROWS:
            result = df.lazy().select(exprs).collect()
        else:
            result = df.select(exprs)
    except FALLBACK_ERRORS:  # the check that fails raises it again on its own
        return frozenset()
    if result.width != len(plan):
        # Results are matched to checks by position, so a missing one would shift the rest
        return frozenset()
    return frozenset(key for (key, _), ok in zip(plan, result.row(0)) if ok is True)


def _batch_plan(
    df: pl.DataFrame,
    schema: type,
    expected_cols: Mapping[str, SchemaColumn],
    dataframe_checks: list[Any],
) -> _BatchPlan:
    frame_schema = df.schema
    # Only the schema's columns, so frames that differ in other columns share one plan
    dtypes = tuple((c, frame_schema[c]) for c in expected_cols if c in frame_schema)
    try:
        plans = _BATCH_PLANS.setdefault(schema, {})
    except TypeError:
        plans = {}
    # A schema whose forward references resolve later keeps the plan from before, which
    # leaves those columns out of the batch; they are then still checked on their own.
    plan = plans.get(dtypes)
    if plan is None:
        plan = _build_batch_plan(dict(dtypes), expected_cols, dataframe_checks)
        if len(plans) >= _MAX_PLANS_PER_SCHEMA:
            del plans[next(iter(plans))]
        plans[dtypes] = plan
    return plan


def _build_batch_plan(
    dtypes: dict[str, pl.DataType],
    expected_cols: Mapping[str, SchemaColumn],
    dataframe_checks: list[Any],
) -> _BatchPlan:
    plan: _BatchPlan = []
    for col_name, column in expected_cols.items():
        dtype = dtypes.get(col_name)
        if dtype is None or column.nested or dtype == pl.Object or is_pattern(col_name):
            continue
        base_type = column.base_type
        col = pl.col(col_name)
        if is_dtype_annotation(base_type):
            if dtype != base_type:
                continue
        elif get_origin(base_type) is Literal:
            allowed_values = get_args(base_type)
            required = not column.nullable and None not in allowed_values
            if not literal_dtype_fits(dtype, allowed_values, required):
                continue  # fails the type check
            is_in = is_in_expr(col, dtype, get_args(base_type))
            if is_in is not None:
                plan.append(((col_name, "literal"), ~(~is_in).fill_null(False).any()))
        elif base_type not in TYPE_CHECKERS or not dtype_passes(dtype, base_type, column.marker):
            # Union columns, and columns that fail the type check or are cast first
            continue
        for i, validator in enumerate(column.validators):
            expr = passing_expr(col, dtype, validator)
            if expr is not None:
                plan.append(((col_name, i), expr))

    for i, check in enumerate(dataframe_checks):
        # Nested keys need comparable_columns, which no expression can build
        if isinstance(check, UniqueCheck) and all(
            c in dtypes
            and dtypes[c] != pl.Object
            and not dtypes[c].is_nested()
            and not is_pattern(c)
            for c in check.columns
        ):
            plan.append(((None, i), ~pl.struct(list(check.columns)).is_duplicated().any()))

    plan = [(key, expr.alias(f"__pavise_{n}")) for n, (key, expr) in enumerate(plan)]
    empty = pl.DataFrame(schema=dtypes)
    # An expression polars rejects for the dtypes alone would fail every batch it is in
    return [(key, expr) for key, expr in plan if _evaluates(empty, expr)]


def _evaluates(df: pl.DataFrame, expr: pl.Expr) -> bool:
    try:
        df.select(expr)
    except FALLBACK_ERRORS:
        return False
    return True


def _exact_columns(df: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """The columns, without polars reading a name like "^a$" or "*" as a pattern."""
    return pl.DataFrame([df.get_column(c) for c in columns])


def _run_unique_check(df: pl.DataFrame, check: UniqueCheck) -> None:
    """Raise with sample duplicate keys and their rows if the key columns are not unique."""
    columns = list(check.columns)
    # An absent column that may be missing leaves no complete key to compare.
    if not all(c in df.columns for c in columns):
        return

    # Compared on comparable_columns, so nested keys are judged as Unique judges them whatever
    # the polars version. Their names are positions, which cannot clash with the helpers.
    keys = pl.DataFrame(
        [
            column
            for i, name in enumerate(columns)
            for column in comparable_columns(df.get_column(name), str(i))
        ]
    )
    duplicated = keys.is_duplicated()
    if not duplicated.any():
        return

    groups = (
        keys.filter(duplicated)
        .with_columns(duplicated.arg_true().alias("row"))
        .group_by(keys.columns, maintain_order=True)
        .agg(pl.col("row").head(MAX_SAMPLE_SIZE), pl.len().alias("count"))
    )
    # Shown from the key columns themselves, taken by exact name: pl.struct would read a name
    # like "^a$" as a pattern
    values = _exact_columns(df, columns)
    duplicates = [
        (values.row(rows[0], named=True), rows, count)
        for rows, count in groups.select("row", "count").head(MAX_SAMPLE_SIZE).iter_rows()
    ]

    def failures() -> list[tuple[Any, Any]]:
        rows = duplicated.arg_true()
        return list(zip(rows.to_list(), values[rows].iter_rows(named=True)))

    raise ValidationError.new_with_duplicate_keys(
        check.columns, duplicates, groups.height, failures
    )


def _run_dataframe_check(df: pl.DataFrame, check: DataFrameCheck, schema_cols: list[str]) -> None:
    """Run a DataFrame-level check and raise with sample violating rows if it fails."""
    result = check.func(df)
    base_message = f"DataFrame check '{check.name}' failed"
    check_name = f"dataframe_check({check.name!r})"

    if isinstance(result, pl.Expr):
        evaluated = df.select(result)
        if evaluated.width != 1:
            raise ValidationError(
                f"DataFrame check '{check.name}' must return an Expr producing a single column, "
                f"got {evaluated.width} columns",
                check=check_name,
            )
        n_chunks = df.n_chunks()
        if (
            n_chunks > 1
            and evaluated.height != 1
            and (evaluated.height != df.height or df.height == n_chunks)
        ):
            # polars < 1.10 evaluates an Expr of literals alone, such as pl.lit(True), once per
            # chunk of the DataFrame. An Expr of a column gives a value per row or one value, so
            # the copy that rechunking makes is paid only when the values do not tell which, as
            # when each chunk holds one row, or when the Expr is wrong and fails below anyway.
            evaluated = df.rechunk().select(result)
        result = evaluated.to_series()
        # Aggregations like pl.col("a").sum() == 100 evaluate to one value for the whole frame.
        if result.len() == 1 and df.height != 1:
            result = result.item()
            if result is None:
                return

    if isinstance(result, bool):
        if not result:
            raise ValidationError(base_message, check=check_name)
        return

    if not isinstance(result, pl.Series) or result.dtype != pl.Boolean:
        if isinstance(result, pl.Series):
            type_name = f"Series of dtype {result.dtype}"
        else:
            type_name = type(result).__name__
        raise ValidationError(
            f"DataFrame check '{check.name}' must return a boolean Series, Expr or bool, "
            f"got {type_name}",
            check=check_name,
        )

    if result.len() != df.height:
        raise ValidationError(
            f"DataFrame check '{check.name}' must return one value per row, "
            f"got {result.len()} values for {df.height} rows",
            check=check_name,
        )

    # Null means the check could not be evaluated for the row, which counts as passing.
    # A mask such as df["^a$"] > 0 is named like a pattern, which Series methods misread.
    invalid_mask = ~result.rename("mask").fill_null(True)
    total_invalid = int(invalid_mask.sum())
    if total_invalid == 0:
        return

    def rows(limit: int) -> list[tuple[Any, Any]]:
        row_numbers = invalid_mask.arg_true().head(limit).to_list()
        if not schema_cols:
            # A frame without columns has no rows to filter, though each row still failed
            return [(row, {}) for row in row_numbers]
        invalid_rows = _exact_columns(df, schema_cols).filter(invalid_mask).head(limit)
        return list(zip(row_numbers, invalid_rows.iter_rows(named=True)))

    samples: list[tuple[Any, ...]] = rows(MAX_SAMPLE_SIZE)
    raise ValidationError.new_with_samples(
        None,
        base_message,
        samples,
        total_invalid,
        check=check_name,
        failures=lambda: rows(total_invalid),
    )


def validate_lazyframe_schema(
    lf: pl.LazyFrame, schema: type, strict: bool = False, errors: ErrorCollector | None = None
) -> None:
    """
    Validate that a Polars LazyFrame conforms to a Protocol schema.

    Only validates schema (column existence and types) without collecting.
    Value-based validators are NOT applied here.

    Args:
        lf: Polars LazyFrame to validate
        schema: Protocol type defining the expected schema
        strict: If True, raise error on extra columns not in schema
        errors: Whether to fail fast; failing fast if None
    """
    if errors is None:
        errors = ErrorCollector()
    lf_schema = lf.collect_schema()
    expected_cols = dataframe_columns(schema)
    check_key_columns(schema, expected_cols)

    for col_name, column in expected_cols.items():
        if column.missing_ok and col_name not in lf_schema.names():
            continue
        with errors.check(col_name):
            _check_lazyframe_column_exists(lf_schema, col_name)
            _check_lazyframe_column_type(lf_schema, col_name, column, schema, strict, errors)

    if strict:
        schema_cols = set(expected_cols.keys())
        lf_cols = set(lf_schema.names())
        extra_cols = lf_cols - schema_cols
        if extra_cols:
            with errors.check():
                raise strict_error(extra_cols)

    errors.raise_errors()


def _check_lazyframe_column_exists(lf_schema: pl.Schema, col_name: str) -> None:
    """Check if a column exists in the LazyFrame schema."""
    if col_name not in lf_schema.names():
        raise ValidationError("missing", column_name=col_name, check="missing")


def _check_lazyframe_column_type(
    lf_schema: pl.Schema,
    col_name: str,
    column: SchemaColumn,
    schema: type,
    strict: bool,
    errors: ErrorCollector,
) -> None:
    """Check if a column has the expected type (schema-level only, no value validation)."""
    base_type, validators = column.base_type, column.validators

    col_dtype = lf_schema[col_name]

    if column.nested:
        field = nested_column_field(schema, col_name, column)
        check_nested_dtype(field, col_dtype, col_name, strict, errors)
        return

    if (
        column.nullable
        and col_dtype == pl.Null
        and base_type in TYPE_CHECKERS
        and not TYPE_CHECKERS[base_type].dtype(col_dtype)
    ):
        # As DataFrame[S] does, which rebuilds such a column in the declared dtype before
        # applying the validators: polars gives pl.Null to a column without values
        col_dtype = declared_dtype(base_type, column.marker)

    # As DataFrame[S] does, before the dtype or the validators: no column can hold such a type
    if isinstance(base_type, tuple):
        _check_supported_types(base_type, col_name)
    elif not is_dtype_annotation(base_type) and get_origin(base_type) is not Literal:
        _check_supported_types((base_type,), col_name)

    if is_dtype_annotation(base_type):
        if col_dtype != base_type:
            raise ValidationError(
                f"expected {dtype_name(base_type)}, got {col_dtype}",
                column_name=col_name,
                check="dtype",
            )
    elif get_origin(base_type) is Literal or isinstance(base_type, tuple):
        # As DataFrame[S] checks each value against the types rather than the dtype: a dtype of
        # one of them, or one that may hold values of several (Object), whose values are checked
        # on collect(). pl.Null passes unless the column is a required Literal of values of
        # one type, as for a column of that type; its nulls are left to collect().
        if isinstance(base_type, tuple):
            types, fits = base_type, dtype_fits(col_dtype, base_type)
        else:
            allowed_values = get_args(base_type)
            types = literal_types(allowed_values)
            required = not column.nullable and None not in allowed_values
            fits = literal_dtype_fits(col_dtype, allowed_values, required)
        if types and not fits:
            raise ValidationError(
                f"expected {type_names(types)}, got {col_dtype}",
                column_name=col_name,
                check="dtype",
            )
    elif not TYPE_CHECKERS[base_type].dtype(col_dtype):
        raise ValidationError(
            f"expected {base_type.__name__}, got {col_dtype}",
            column_name=col_name,
            check="dtype",
        )
    else:
        _check_marker(col_dtype, base_type, column.marker, col_name)

    # Orderability depends only on the dtype, so reject it here instead of waiting for collect().
    # After the dtype, as DataFrame[S] runs the validators only on a column of the right type.
    # Each on its own, as DataFrame[S] reports every validator that fails.
    for validator in validators:
        if isinstance(validator, BOUND_VALIDATORS):
            with errors.check():
                require_orderable_dtype(col_dtype, validator, col_name)


def _invalid_value_mask(
    series: pl.Series, is_valid: Callable[[Any], bool], null_valid: bool
) -> pl.Series:
    """
    Return a boolean mask of values rejected by ``is_valid``, calling it as rarely as possible.

    ``is_valid`` must depend only on the value's type for non-null values (an isinstance check),
    which holds for every TYPE_CHECKERS value checker.
    """
    if series.dtype == pl.Object:
        cache: dict[type, bool] = {}

        def is_invalid(value: Any) -> bool:
            if value is None:
                return not null_valid
            value_type = type(value)
            if value_type not in cache:
                cache[value_type] = not is_valid(value)
            return cache[value_type]

        # map_elements panics on Object Series before polars 1.36
        return pl.Series(
            series.name, [is_invalid(value) for value in series.to_list()], dtype=pl.Boolean
        )

    # Non-null values of any non-Object dtype all share one Python type, so a single element
    # decides for the whole column.
    is_null = series.is_null()
    null_count = series.null_count()
    invalid_non_null = False
    if null_count < series.len():
        first = 0 if null_count == 0 else int(is_null.arg_min())  # type: ignore[arg-type]
        invalid_non_null = not is_valid(series[first])
    return (is_null & (not null_valid)) | (~is_null & invalid_non_null)


def _raise_type_error_with_samples(
    series: pl.Series, col_name: str, checker: TypeChecker, expected_type: type, actual_dtype: Any
) -> None:
    """Raise TypeError with sample invalid values."""
    invalid_mask = _invalid_value_mask(series, checker.value, null_valid=True)
    samples, total_invalid = get_invalid_samples(series, invalid_mask)

    raise ValidationError.new_with_samples(
        col_name,
        f"expected {expected_type.__name__}, got {actual_dtype}",
        samples,
        total_invalid,
        check="dtype",
        failures=invalid_values(series, invalid_mask),
    )


def _null_error(series: pl.Series, col_name: str) -> ValidationError:
    return ValidationError(
        "is non-optional but contains null values",
        column_name=col_name,
        check="nullable",
        failures=lambda: [(row, None) for row in series.is_null().arg_true().to_list()],
    )


def is_all_null(series: pl.Series) -> bool:
    """Whether ``series`` holds only nulls (or nothing), whatever its dtype."""
    return series.null_count() == series.len()


def all_null_series(name: str, length: int, dtype: pl.DataType) -> pl.Series:
    # Built anew rather than cast: polars cannot cast every dtype to every other, even nulls.
    # Rechunked as polars < 1.9 leaves a Null series from extend_constant in two chunks, and
    # evaluates pl.lit once per chunk: the DataFrame coerce gives back would get a value per
    # chunk from pl.lit. DataFrame checks rechunk on their own (_run_dataframe_check) (#268).
    return pl.Series(name, [], dtype=dtype).extend_constant(None, length).rechunk()


def all_null_fits(series: pl.Series, types: tuple[Any, ...]) -> bool:
    """
    Whether a column of only nulls is in a dtype that may hold one of ``types``: pl.Null, which
    polars gives a column without values, or a dtype ``dtype_fits`` accepts.
    """
    return dtype_fits(series.dtype, types)


def literal_dtype_fits(dtype: pl.DataType, allowed_values: tuple[Any, ...], required: bool) -> bool:
    """
    Whether a Literal column in ``dtype`` may hold its values. A Literal of values of one type
    is a column of that type, which takes pl.Null only when it is Optional, even without rows;
    values of several types or of no dtype have none to rebuild the column in.
    """
    types = literal_types(allowed_values)
    if required and dtype == pl.Null and len(types) == 1 and types[0] in TYPE_CHECKERS:
        return False
    return dtype_fits(dtype, types)


def dtype_fits(dtype: pl.DataType, types: tuple[Any, ...]) -> bool:
    """
    Whether a column in ``dtype`` may hold one of ``types``: pl.Null, or the dtype of one of the
    types. A union also takes Object, which polars gives a column of values of several types.
    """
    if dtype == pl.Null or (len(types) > 1 and dtype == pl.Object):
        return True
    if any(t not in TYPE_CHECKERS for t in types):
        # No dtype tells whether it holds such values (bytes, Enum members)
        return True
    if str in types and isinstance(dtype, (pl.Categorical, pl.Enum)):
        # As for the values, which the Literal check reads as strings
        return True
    return any(TYPE_CHECKERS[t].dtype(dtype) for t in types)


def _check_all_null_dtype(series: pl.Series, types: tuple[Any, ...], col_name: str) -> None:
    """
    Reject a column of only nulls in a dtype none of ``types`` has.

    Literal and union columns check their values one by one, which a column of only nulls
    passes whatever its dtype, while DataFrame[S] promises that the column holds those types.
    """
    if types and is_all_null(series) and not all_null_fits(series, types):
        raise ValidationError(
            f"expected {type_names(types)}, got {series.dtype}",
            column_name=col_name,
            check="dtype",
        )


def _check_union_values(series: pl.Series, types: tuple[Any, ...], col_name: str) -> None:
    """Reject values none of ``types`` holds, and a column of only nulls in a dtype none of
    them has."""
    _check_all_null_dtype(series, types, col_name)
    invalid_mask = _union_invalid_mask(series, types)
    if invalid_mask.any():
        raise _dtype_error(series, types, col_name, invalid_mask)


def _union_invalid_mask(series: pl.Series, types: tuple[Any, ...]) -> pl.Series:
    return _invalid_value_mask(
        series, lambda value: any(TYPE_CHECKERS[t].value(value) for t in types), null_valid=True
    )


def _dtype_error(
    series: pl.Series, types: tuple[Any, ...], col_name: str, invalid_mask: pl.Series
) -> ValidationError:
    samples, total_invalid = get_invalid_samples(series, invalid_mask)
    return ValidationError.new_with_samples(
        col_name,
        f"expected {type_names(types)}, got {series.dtype}",
        samples,
        total_invalid,
        repr,
        check="dtype",
        failures=invalid_values(series, invalid_mask),
    )


def _check_literal_types(
    series: pl.Series, allowed_values: tuple[Any, ...], required: bool, col_name: str
) -> None:
    """
    Reject a Literal column in a dtype none of its values' types has, as a column of those
    types (or their union) would be rejected, before its values are compared: 1.0 == 1 and
    True == 1 would let a Float64 or Boolean column pass Literal[1].
    """
    types = literal_types(allowed_values)
    if not types or any(t not in TYPE_CHECKERS for t in types):
        # No dtype tells whether it holds such values (bytes, Enum members)
        return
    if literal_dtype_fits(series.dtype, allowed_values, required):
        if series.dtype == pl.Object:
            # Object holds values of any type, so each one is checked as a union checks them
            _check_union_values(series, types, col_name)
        return
    if is_all_null(series):
        raise ValidationError(
            f"expected {type_names(types)}, got {series.dtype}",
            column_name=col_name,
            check="dtype",
        )
    # Rejected even if each value is of the types (ints in Object), as LazyFrame rejects the
    # dtype; the samples are the values of no such type, as for a column of one type
    raise _dtype_error(series, types, col_name, _union_invalid_mask(series, types))


def _check_supported_types(types: tuple[Any, ...], col_name: str) -> None:
    """Reject a type no column can hold, whatever the column's dtype or values."""
    for t in types:
        if t not in TYPE_CHECKERS:
            raise ValidationError(f"unsupported type: {t}", column_name=col_name)


def _check_column_exists(df: pl.DataFrame, col_name: str) -> None:
    """Check if a column exists in the DataFrame."""
    if col_name not in df.columns:
        raise ValidationError("missing", column_name=col_name, check="missing")


def _check_column_type(
    df: pl.DataFrame,
    col_name: str,
    column: SchemaColumn,
    schema: type,
    strict: bool,
    passed: frozenset[_CheckKey],
    errors: ErrorCollector,
) -> None:
    """Check if a column has the expected type and apply validators, except those in passed."""
    base_type, validators, is_optional = column.base_type, column.validators, column.nullable
    series = column_values(df, col_name)

    if column.nested:
        field = nested_column_field(schema, col_name, column)
        check_nested_dtype(field, series.dtype, col_name, strict, errors)
        check_nested_values(field, series, col_name, errors)
        return

    if is_dtype_annotation(base_type):
        col_dtype = series.dtype
        if col_dtype != base_type:
            raise ValidationError(
                f"expected {dtype_name(base_type)}, got {col_dtype}",
                column_name=col_name,
                check="dtype",
            )
        # After the dtype, as for other columns. A dtype says nothing about nulls, so Optional
        # decides whether they are allowed.
        if not is_optional and series.null_count() > 0:
            raise _null_error(series, col_name)
        _apply_validators(series, validators, col_name, passed, errors)
        return

    if get_origin(base_type) is Literal:
        allowed_values = get_args(base_type)
        required = not is_optional and None not in allowed_values
        # Before the nulls, as for a column of the type of its values
        _check_literal_types(series, allowed_values, required, col_name)
        if required and series.null_count() > 0:
            raise _null_error(series, col_name)
        if (col_name, "literal") not in passed:
            # is_in propagates nulls, so nulls never count as invalid values here
            invalid_mask = ~is_in_values(series, allowed_values)
            if invalid_mask.any():
                samples, total_invalid = get_invalid_samples(series, invalid_mask)
                raise ValidationError.new_with_samples(
                    col_name,
                    f"expected one of {allowed_values}, got invalid values",
                    samples,
                    total_invalid,
                    repr,
                    check="literal",
                    failures=invalid_values(series, invalid_mask),
                )
        _apply_validators(series, validators, col_name, passed, errors)
        return

    # Handle Union types (represented as tuple)
    if isinstance(base_type, tuple):
        union_types = base_type
        _check_supported_types(union_types, col_name)

        # Before the types, as for other columns
        if not is_optional and series.null_count() > 0:
            raise _null_error(series, col_name)
        _check_union_values(series, union_types, col_name)

        _apply_validators(series, validators, col_name, passed, errors)
        return

    _check_supported_types((base_type,), col_name)

    checker = TYPE_CHECKERS[base_type]
    col_dtype = series.dtype
    if not checker.dtype(col_dtype):
        # polars builds an all-null column as pl.Null since it has no values to infer a dtype
        # from. Validators reject pl.Null, while nulls of the declared type are skipped by them.
        # A column of only nulls in a dtype of another type fails, as coerce would rebuild it.
        if not (is_optional and col_dtype == pl.Null):
            _raise_type_error_with_samples(series, col_name, checker, base_type, col_dtype)
        series = all_null_series(
            series.name, series.len(), declared_dtype(base_type, column.marker)
        )
    else:
        _check_marker(col_dtype, base_type, column.marker, col_name)

    if not is_optional and series.null_count() > 0:
        raise _null_error(series, col_name)

    _apply_validators(series, validators, col_name, passed, errors)


def _check_marker(
    dtype: pl.DataType, base_type: Any, marker: DtypeMarker | None, col_name: str
) -> None:
    """Reject a dtype of the column's type that the marker narrows away, such as Int32 for Int64."""
    if marker is not None and not marker_fits(marker, dtype):
        raise ValidationError(
            f"expected {marked_type_name(base_type, marker)}, got {dtype}",
            column_name=col_name,
            check="dtype",
        )


def _apply_validators(
    series: pl.Series,
    validators: tuple[Any, ...],
    col_name: str,
    passed: frozenset[_CheckKey],
    errors: ErrorCollector,
) -> None:
    for i, validator in enumerate(validators):
        if (col_name, i) not in passed:
            with errors.check():
                apply_validator(series, validator, col_name)
