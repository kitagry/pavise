"""Common validation functions for DataFrame schema checking."""

from __future__ import annotations

import itertools
import types
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import (
    Annotated,
    Any,
    Literal,
    Union,
    get_args,
    get_origin,
)

import numpy as np
import pandas as pd

from pavise._annotations import (
    INDEX_COLUMN_NAME,
    DtypeMarker,
    SchemaColumn,
    dataframe_columns,
    literal_types,
    marked_type_name,
    nested_column_field,
    split_dtype_marker,
    split_sensitive,
)
from pavise._errors import ErrorCollector, strict_error
from pavise._pandas.markers import marker_dtype, marker_fits
from pavise._pandas.nested import check_nested_column
from pavise._pandas.validator_impl import (
    MAX_SAMPLE_SIZE,
    _to_python_scalars,
    apply_validators,
    get_invalid_samples,
    invalid_values,
    is_arrow_type,
)
from pavise.checks import DataFrameCheck, UniqueCheck, check_key_columns, get_dataframe_checks
from pavise.exceptions import ValidationError

# How messages name the index, which the backend-independent errors cannot tell from a column
INDEX_LABEL = "Index"


def index_level_label(level: int, name: Any) -> str:
    """How messages name a level of a MultiIndex."""
    return f"Index level {level}" + ("" if name is None else f" ({name!r})")


@dataclass
class TypeChecker:
    """Type checker with both dtype-level and value-level validation."""

    dtype: Callable[[pd.Series | pd.Index], bool]  # Check dtype of entire Series
    value: Callable[[Any], bool]  # Check individual values


def type_check_str(df: pd.Series | pd.Index) -> bool:
    df = pd.Series(df)
    if pd.api.types.is_string_dtype(df):
        return True
    elif df.dtype == object:
        # infer_dtype scans in C; only fall back to the exact per-element check when it is unsure.
        if pd.api.types.infer_dtype(df, skipna=True) in ("string", "empty"):
            return True
        return not _invalid_value_mask(df, lambda x: isinstance(x, str), null_valid=True).any()
    return False


def type_check_date(df: pd.Series | pd.Index) -> bool:
    df = pd.Series(df)
    if pd.api.types.is_datetime64_any_dtype(df):
        return True
    elif is_arrow_type(df, "is_date") or is_arrow_type(df, "is_timestamp"):
        return True
    elif df.dtype == object:
        if pd.api.types.infer_dtype(df, skipna=True) in ("date", "datetime", "empty"):
            return True
        return not _invalid_value_mask(df, lambda x: isinstance(x, date), null_valid=True).any()
    return False


def type_check_datetime(df: pd.Series | pd.Index) -> bool:
    df = pd.Series(df)
    # pandas 3 reports pyarrow date columns as datetime64-like, but their values are dates
    if is_arrow_type(df, "is_date"):
        return False
    return pd.api.types.is_datetime64_any_dtype(df) or is_arrow_type(df, "is_timestamp")


def type_check_timedelta(df: pd.Series | pd.Index) -> bool:
    df = pd.Series(df)
    return pd.api.types.is_timedelta64_dtype(df) or is_arrow_type(df, "is_duration")


def _invalid_value_mask(
    series: pd.Series, is_valid: Callable[[Any], bool], null_valid: bool
) -> pd.Series:
    """
    Return a boolean mask of values rejected by ``is_valid``, calling it as rarely as possible.

    ``is_valid`` must depend only on the value's type for non-null values (an isinstance check),
    which holds for every TYPE_CHECKERS value checker.
    """
    if isinstance(series.dtype, pd.SparseDtype):
        # SparseArray.map rejects mappers that send a stored value to the fill value's result,
        # and Sparse[object] may mix Python types, so check the dense values instead.
        series = series.sparse.to_dense()
    na = series.isna().to_numpy(dtype=bool)
    valid = np.full(len(series), null_valid, dtype=bool)
    nonnull = ~na
    if not nonnull.any():
        return pd.Series(~valid, index=series.index)

    if series.dtype == object or isinstance(series.dtype, pd.CategoricalDtype):
        cache: dict[type, bool] = {}

        def check(value: Any) -> bool:
            value_type = type(value)
            if value_type not in cache:
                cache[value_type] = bool(is_valid(value))
            return cache[value_type]

        valid[nonnull] = series.loc[nonnull].apply(check).to_numpy(dtype=bool)
    else:
        # Non-null values of any other dtype all share one Python type, so a single element
        # decides for the whole column. Slice + apply to box the value exactly as apply would.
        first = int(np.argmax(nonnull))
        valid[nonnull] = bool(series.iloc[first : first + 1].apply(is_valid).iloc[0])
    return pd.Series(~valid, index=series.index)


TYPE_CHECKERS = {
    int: TypeChecker(
        dtype=pd.api.types.is_integer_dtype,
        # bool is a subclass of int, while an int column rejects a bool column (np.bool_ is
        # no np.integer); numpy counts timedelta64 as an integer, though it is a duration
        value=lambda x: (
            (isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.timedelta64)))
            or pd.isna(x)
        ),
    ),
    float: TypeChecker(
        dtype=pd.api.types.is_float_dtype,
        value=lambda x: isinstance(x, (float, np.floating)) or pd.isna(x),
    ),
    str: TypeChecker(
        dtype=type_check_str,
        value=lambda x: isinstance(x, str) or pd.isna(x),
    ),
    bool: TypeChecker(
        dtype=pd.api.types.is_bool_dtype,
        value=lambda x: isinstance(x, (bool, np.bool_)) or pd.isna(x),
    ),
    datetime: TypeChecker(
        dtype=type_check_datetime,
        value=lambda x: isinstance(x, (pd.Timestamp, datetime)) or pd.isna(x),
    ),
    date: TypeChecker(
        dtype=type_check_date,
        value=lambda x: isinstance(x, (pd.Timestamp, datetime, date)) or pd.isna(x),
    ),
    timedelta: TypeChecker(
        dtype=type_check_timedelta,
        value=lambda x: isinstance(x, (pd.Timedelta, timedelta)) or pd.isna(x),
    ),
    Any: TypeChecker(
        dtype=lambda _: True,
        value=lambda _: True,
    ),
}

# Mapping from Python type to pandas dtype for creating empty DataFrames
TYPE_TO_DTYPE = {
    int: "int64",
    float: "float64",
    str: "object",
    bool: "bool",
    datetime: "datetime64[ns]",
    # pandas has no date dtype without pyarrow; datetime.date objects compare with dates,
    # which datetime64 values (pd.Timestamp) do not
    date: "object",
    timedelta: "timedelta64[ns]",
    Any: "object",
}

# TYPE_TO_DTYPE with null-capable dtypes, used to give an all-null column the declared type
NULLABLE_TYPE_TO_DTYPE = {**TYPE_TO_DTYPE, int: "Int64", bool: "boolean"}


def validate_dataframe(
    df: pd.DataFrame, schema: type, strict: bool = False, errors: ErrorCollector | None = None
) -> None:
    """
    Validate that a DataFrame conforms to a Protocol schema.

    Args:
        df: DataFrame to validate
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

    for col_name, column in expected_cols.items():
        if col_name == INDEX_COLUMN_NAME:
            with errors.check(col_name):
                if column.missing_ok:
                    raise ValidationError(
                        "the index always exists, so it cannot be marked as possibly missing",
                        column_name=col_name,
                        label=INDEX_LABEL,
                    )
                _check_index_type(df, column.annotation, errors)
        else:
            if column.missing_ok and col_name not in df.columns:
                continue
            if col_name in errors.failed_columns:
                continue
            with errors.check(col_name):
                _check_column_exists(df, col_name)
                _check_column_unique(df, col_name)
                _check_column_type(df, col_name, column, schema, strict, errors)

    schema_cols = [c for c in expected_cols if c != INDEX_COLUMN_NAME and c in df.columns]
    if strict:
        extra_cols = set(df.columns) - set(schema_cols)
        if extra_cols:
            with errors.check():
                raise strict_error(extra_cols)

    for check in get_dataframe_checks(schema):
        if isinstance(check, UniqueCheck):
            # Keys are compared by value, which is only meaningful in columns of their type
            if errors.failed_columns.isdisjoint(check.columns):
                with errors.check():
                    _run_unique_check(df, check)
        # A check function may read any column, so it runs only when they all passed
        elif not errors.failed_columns:
            with errors.check():
                _run_dataframe_check(df, check, schema_cols)

    errors.raise_errors()


def _run_unique_check(df: pd.DataFrame, check: UniqueCheck) -> None:
    """Raise with sample duplicate keys and their rows if the key columns are not unique."""
    columns = list(check.columns)
    # An absent column that may be missing leaves no complete key to compare.
    if not all(c in df.columns for c in columns):
        return

    # keep=False also marks first occurrences for the error, which is slower than the
    # default, so pay for it only once a duplicate is known to exist.
    compared = df
    try:
        if not _has_duplicate_rows(df, columns):
            return
        # pandas < 3 hashes strings only up to their first NUL character, which can only
        # merge distinct keys, so look for strings holding one once a duplicate is found
        # and compare them with the NULs written out instead.
        compared = _with_nuls_escaped(df, columns)
        if compared is not df and not _has_duplicate_rows(compared, columns):
            return
        keys = compared.loc[:, columns]
    except (TypeError, NotImplementedError):
        # Lists and dicts are unhashable, and pyarrow cannot hash list columns either,
        # so compare such values by content instead.
        compared = _with_nuls_escaped(compared, columns)
        keys = compared.loc[:, columns].apply(lambda col: col.astype(object).map(_hashable))
        if not keys.duplicated().any():
            return
    duplicated = keys.duplicated(keep=False)

    positions = np.flatnonzero(duplicated.to_numpy(dtype=bool))
    # Index by position so the samples can be taken from the original values, whatever
    # the DataFrame's index holds.
    duplicate_keys = keys.iloc[positions].set_axis(positions)
    # Group by the Series rather than their names: a name shared with an index level is
    # ambiguous to groupby. observed=True keeps unused categories out of the groups.
    groups = duplicate_keys.groupby(
        [duplicate_keys[c] for c in columns], dropna=False, sort=False, observed=True
    )
    duplicates = [
        (
            df.iloc[group.index[:1], df.columns.get_indexer_for(columns)].to_dict("records")[0],
            df.index[group.index[:MAX_SAMPLE_SIZE]].tolist(),
            len(group),
        )
        for _, group in itertools.islice(groups, MAX_SAMPLE_SIZE)
    ]

    # Taken now, so changes to the DataFrame after the error do not show in it
    duplicated_rows = df.iloc[positions, df.columns.get_indexer_for(columns)].copy()

    def failures() -> list[tuple[Any, Any]]:
        return list(zip(duplicated_rows.index.tolist(), duplicated_rows.to_dict("records")))

    raise ValidationError.new_with_duplicate_keys(
        check.columns, duplicates, groups.ngroups, failures
    )


# pandas 3 hashes the whole string, NUL characters included
_HASHES_PAST_NUL = int(pd.__version__.split(".")[0]) >= 3


def _with_nuls_escaped(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The DataFrame with NUL characters written out in the given columns, or df if none has one."""
    escaped = {c: _escape_nuls(df.loc[:, c]) for c in columns}
    escaped = {c: series for c, series in escaped.items() if series is not None}
    if not escaped:
        return df
    # Set the columns one by one rather than through DataFrame.assign, whose keyword
    # arguments cannot name a column "self".
    result = df.copy(deep=False)
    for column, series in escaped.items():
        result[column] = series
    return result


def _escape_nuls(series: pd.Series) -> pd.Series | None:
    """The column with NUL characters in its strings written out, or None if it holds none.

    Backslashes are doubled first, so two strings are equal after escaping only if they were
    equal before.
    """
    dtype = series.dtype
    if _HASHES_PAST_NUL or not (
        pd.api.types.is_object_dtype(dtype)
        or (isinstance(dtype, pd.StringDtype) and dtype.storage == "python")
    ):
        return None
    values = series.to_numpy(dtype=object)
    if not any(isinstance(v, str) and "\x00" in v for v in values):
        return None
    escaped = [
        v.replace("\\", "\\\\").replace("\x00", "\\0") if isinstance(v, str) else v for v in values
    ]
    return pd.Series(escaped, index=series.index, dtype=object, name=series.name)


def _has_duplicate_rows(df: pd.DataFrame, columns: list[str]) -> bool:
    """Tell whether two rows hold equal values in every given column, nulls being equal.

    This is DataFrame.duplicated without building a DataFrame of the columns: selecting
    them with df.loc and boxing every column again costs more than the check itself on
    small frames, and df.duplicated(subset=...) goes through every column of a wide frame.
    """
    if len(columns) == 1:
        # One pass over the values, as DataFrame.duplicated does for a single column.
        return bool(df[columns[0]].duplicated().any())
    ids: Any = None
    id_count = 1
    for column in columns:
        series = df[column]
        # Series.values turns periods and intervals into objects and drops the time zone,
        # and pandas 3.1 warns about it; the array of an extension dtype keeps them.
        values = series.to_numpy() if isinstance(series.dtype, np.dtype) else series.array
        codes, uniques = pd.factorize(values, size_hint=len(df))
        if len(uniques) == len(df):
            # Every row holds a distinct value here, so no two rows can be equal.
            return False
        # factorize gives every null -1; shift the codes so that nulls get a key of their own.
        # The arrays are ours, so update them in place rather than allocating new ones.
        codes += 1
        size = len(uniques) + 1
        if ids is None:
            ids = codes
        else:
            if id_count * size > np.iinfo(ids.dtype).max:
                ids, unique_ids = pd.factorize(ids)
                id_count = len(unique_ids)
            ids *= size
            ids += codes
        id_count *= size
    return bool(pd.Series(ids, copy=False).duplicated().any())


def _hashable(value: Any) -> Any:
    """Turn a list, tuple, array, dict or set into a hashable value equal by content."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_hashable(v) for v in value))
    if isinstance(value, dict):
        return (dict, frozenset((k, _hashable(v)) for k, v in value.items()))
    if isinstance(value, set):
        return frozenset(value)
    return value


def _run_dataframe_check(df: pd.DataFrame, check: DataFrameCheck, schema_cols: list[str]) -> None:
    """Run a DataFrame-level check and raise with sample violating rows if it fails."""
    result = check.func(df)
    base_message = f"DataFrame check '{check.name}' failed"
    check_name = f"dataframe_check({check.name!r})"

    if isinstance(result, (bool, np.bool_)):
        if not result:
            raise ValidationError(base_message, check=check_name)
        return

    if not isinstance(result, pd.Series):
        raise ValidationError(
            f"DataFrame check '{check.name}' must return a boolean Series or bool, "
            f"got {type(result).__name__}",
            check=check_name,
        )

    # Row-wise helpers like df.apply(..., axis=1) lose the bool dtype on an empty DataFrame.
    if result.empty and df.empty:
        return

    if not pd.api.types.is_bool_dtype(result):
        raise ValidationError(
            f"DataFrame check '{check.name}' must return a boolean Series or bool, "
            f"got Series of dtype {result.dtype}",
            check=check_name,
        )

    if not result.index.equals(df.index):
        raise ValidationError(
            f"DataFrame check '{check.name}' must return a Series aligned with the "
            "DataFrame's index",
            check=check_name,
        )

    # Null means the check could not be evaluated for the row, which counts as passing.
    invalid_mask = ~result.fillna(True).astype(bool)
    total_invalid = int(invalid_mask.sum())
    if total_invalid == 0:
        return

    positions = np.flatnonzero(invalid_mask.to_numpy(dtype=bool))

    # Taken now, so changes to the DataFrame after the error do not show in it
    invalid_rows = df.iloc[positions][schema_cols].copy()

    def rows(limit: int) -> list[tuple[Any, Any]]:
        head = invalid_rows.iloc[:limit]
        return list(zip(head.index.tolist(), head.to_dict("records")))

    raise ValidationError.new_with_samples(
        None,
        base_message,
        rows(MAX_SAMPLE_SIZE),
        total_invalid,
        check=check_name,
        failures=lambda: rows(total_invalid),
    )


def _extract_index_name_type_and_validators(
    annotation: type,
) -> tuple[type, str | tuple[str, ...] | None, list[Any], bool]:
    """
    Extract base type, index name, validators, and nullable flag from an index type annotation.

    Args:
        annotation: Type annotation for index (e.g., int, Annotated[int, "user_id"])

    Returns:
        Tuple of (base_type, index_name, validators, is_optional)
        - For Annotated[int, "user_id"]: (int, "user_id", [], False)
        - For Annotated[int, "user_id", Range(0, 100)]: (int, "user_id", [Range(0, 100)], False)
        - For Annotated[tuple[str, int], ("region", "user_id")]:
            (tuple[str, int], ("region", "user_id"), [], False)
        - For Annotated[int, Range(0, 100)]: (int, None, [Range(0, 100)], False)
        - For int: (int, None, [], False)
    """
    index_name = None
    validators = []
    is_optional = False
    markers: list[Any] = []

    if get_origin(annotation) is Annotated:
        args = get_args(annotation)
        # Sensitive changes only how errors show values, which validation does not see
        metadata, _ = split_sensitive(list(args[1:]))
        markers = [m for m in metadata if isinstance(m, DtypeMarker)]
        metadata = [m for m in metadata if not isinstance(m, DtypeMarker)]

        if metadata and isinstance(metadata[0], (str, tuple)):
            index_name = metadata[0]
            validators = metadata[1:]
        else:
            validators = metadata

        annotation = args[0]

    origin = get_origin(annotation)
    # Handle both Union[int, str] and int | str (PEP 604)
    if origin is Union or isinstance(annotation, types.UnionType):
        args = get_args(annotation)
        if len(args) == 2 and type(None) in args:
            is_optional = True
            annotation = args[0] if args[1] is type(None) else args[1]

    # Markers stay on the type (inside Optional), as on each level of a MultiIndex:
    # index_level_type
    marked: Any = Annotated[(annotation, *markers)] if markers else annotation
    return marked, index_name, validators, is_optional


def _check_index_type(df: pd.DataFrame, expected_type: type, errors: ErrorCollector) -> None:
    """Check if index has the expected type and name."""
    base_type, index_name, validators, is_optional = _extract_index_name_type_and_validators(
        expected_type
    )

    if get_origin(base_type) is tuple:
        if not (index_name is None or isinstance(index_name, tuple)):
            raise ValidationError(
                "MultiIndex must have a tuple of names specified in Annotated",
                INDEX_COLUMN_NAME,
                label=INDEX_LABEL,
            )
        _check_multiindex_type(df, base_type, index_name, validators, is_optional, errors)
        return

    if index_name is not None and df.index.name != index_name:
        raise ValidationError(
            f"name expected '{index_name}', got {df.index.name!r}",
            INDEX_COLUMN_NAME,
            check="index_name",
            label=INDEX_LABEL,
        )
    # Labelled by themselves, so errors report each row by its label as for columns. A
    # MultiIndex cannot make a Series, and its tuples fail the type check of a single index.
    values = pd.Series(df.index.to_flat_index(), index=df.index)
    if not is_optional and isinstance(df.index, pd.MultiIndex):
        # A tuple holding a null is not null itself, so the levels are looked into
        nulls = np.zeros(len(df.index), dtype=bool)
        for level in range(df.index.nlevels):
            nulls |= df.index.get_level_values(level).isna()
        if nulls.any():
            raise _null_error(values.mask(nulls), INDEX_COLUMN_NAME, INDEX_LABEL)
    _check_index_values(values, base_type, is_optional, validators, errors, INDEX_LABEL)


def _check_index_values(
    values: pd.Series,
    base_type: Any,
    is_optional: bool,
    validators: list[Any],
    errors: ErrorCollector,
    label: str,
) -> None:
    """Check the type, nulls and validators of the index or a level of a MultiIndex."""
    base_type, marker = index_level_type(base_type, label)
    if base_type not in TYPE_CHECKERS:
        raise ValidationError(f"unsupported type: {base_type}", INDEX_COLUMN_NAME, label=label)

    # Before the dtype, as for columns: an int index with nulls is float64 or Int64
    if not is_optional and values.isna().any():
        raise _null_error(values, INDEX_COLUMN_NAME, label)

    checker = TYPE_CHECKERS[base_type]
    if not checker.dtype(values):
        invalid_mask = _invalid_value_mask(values, checker.value, null_valid=True)
        samples, total_invalid = get_invalid_samples(values, invalid_mask)
        raise ValidationError.new_with_samples(
            INDEX_COLUMN_NAME,
            f"expected {base_type.__name__}, got {values.dtype}",
            samples,
            total_invalid,
            check="dtype",
            failures=invalid_values(values, invalid_mask),
            label=label,
        )
    _check_marker(values.dtype, base_type, marker, INDEX_COLUMN_NAME, label)

    apply_validators(values, validators, INDEX_COLUMN_NAME, base_type, errors, label)


def index_level_type(level_type: Any, label: str | None) -> tuple[Any, DtypeMarker | None]:
    """The type of the index or a MultiIndex level, and its marker (Annotated[int, Bits(32)])."""
    if get_origin(level_type) is not Annotated:
        return level_type, None
    base_type, *metadata = get_args(level_type)
    rest, marker = split_dtype_marker(metadata, base_type, INDEX_COLUMN_NAME, label)
    if rest:
        # The index takes validators on the whole annotation only
        return level_type, None
    return base_type, marker


def _check_multiindex_type(
    df: pd.DataFrame,
    expected_types: type,
    index_names: tuple[str, ...] | None,
    validators: list[Any],
    is_optional: bool,
    errors: ErrorCollector,
) -> None:
    """Check if MultiIndex has the expected types and names."""
    level_types = get_args(expected_types)

    if not isinstance(df.index, pd.MultiIndex):
        raise ValidationError(
            f"expected MultiIndex with {len(level_types)} levels, got {type(df.index).__name__}",
            INDEX_COLUMN_NAME,
            check="dtype",
            label=INDEX_LABEL,
        )

    if len(df.index.levels) != len(level_types):
        raise ValidationError(
            f"expected MultiIndex with {len(level_types)} levels, got {len(df.index.levels)}",
            INDEX_COLUMN_NAME,
            check="dtype",
            label=INDEX_LABEL,
        )

    if index_names is not None and tuple(df.index.names) != index_names:
        raise ValidationError(
            f"names expected {index_names!r}, got {tuple(df.index.names)!r}",
            INDEX_COLUMN_NAME,
            check="index_name",
            label=INDEX_LABEL,
        )

    for level_idx, level_type in enumerate(level_types):
        label = index_level_label(level_idx, df.index.names[level_idx])
        values = pd.Series(df.index.get_level_values(level_idx), index=df.index)
        _check_index_values(values, level_type, is_optional, validators, errors, label)


def _check_column_exists(df: pd.DataFrame, col_name: str) -> None:
    """Check if a column exists in the DataFrame."""
    if col_name not in df.columns:
        raise ValidationError("missing", column_name=col_name, check="missing")


def _check_column_unique(df: pd.DataFrame, col_name: str) -> None:
    """Check that at most one DataFrame column has the name, so the column to validate is clear."""
    # is_unique is cached on the Index, so frames without duplicate names pay for it once.
    if df.columns.is_unique:
        return
    count = len(df.columns.get_indexer_for([col_name]))
    if count > 1:
        raise ValidationError(
            f"is duplicated ({count} columns have this name)",
            column_name=col_name,
            check="duplicate_column",
        )


def _null_error(series: pd.Series, col_name: str, label: str | None = None) -> ValidationError:
    # An Index cannot change, so taking it now keeps the rows as they were
    null_rows = series.index[series.isna().to_numpy()]
    return ValidationError(
        "is non-optional but contains null values",
        column_name=col_name,
        check="nullable",
        failures=lambda: [(row, None) for row in _to_python_scalars(null_rows.tolist())],
        label=label,
    )


def is_all_null(series: pd.Series) -> bool:
    """Whether ``series`` holds only nulls (or nothing), whatever its dtype."""
    return bool(series.isna().all())


def _is_untyped_all_null(series: pd.Series, base_type: Any) -> bool:
    """
    Whether ``series`` holds only nulls in a dtype that tells nothing of its type.

    pandas gives a column without values the object dtype. float64 tells nothing either for
    a number column, since pandas stores integers with nulls as float64, but for a column of
    another type (str, datetime, ...) it is a type of its own, which DataFrame[S] would carry
    on with; such a column has to be coerced.
    """
    if series.dtype == np.dtype(object):
        untyped = True
    elif series.dtype == np.dtype(np.float64):
        # A float column passes its type check on float64 already
        untyped = base_type is int
    else:
        untyped = False
    return untyped and is_all_null(series)


def all_null_like(series: pd.Series, dtype: str) -> pd.Series:
    """A column of only nulls in ``dtype``, with the index and name of ``series``."""
    # Built anew rather than converted: pandas cannot convert every dtype to every other,
    # even nulls (datetime64 to Int64)
    if dtype == "object":
        # Without values, an object Series is filled with NaN, while None is the null of str
        return pd.Series([None] * len(series), index=series.index, dtype=object, name=series.name)
    return pd.Series(index=series.index, dtype=dtype, name=series.name)


def all_null_fits(series: pd.Series, types: tuple[Any, ...]) -> bool:
    """
    Whether a column of only nulls is in a dtype that may hold one of ``types``: the dtype
    pandas gives a column without values, or the dtype of one of the types.
    """
    if any(t not in TYPE_CHECKERS for t in types):
        # No dtype tells whether it holds such values (bytes, Enum members)
        return True
    series = _categories_or_self(series)
    return any(_is_untyped_all_null(series, t) or TYPE_CHECKERS[t].dtype(series) for t in types)


def _categories_or_self(series: pd.Series) -> pd.Series:
    """The categories of a category column, whose dtype tells the type of its values, or the
    column itself."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return pd.Series(series.cat.categories, dtype=series.cat.categories.dtype)
    return series


def _check_all_null_dtype(series: pd.Series, types: tuple[Any, ...], col_name: str) -> None:
    """
    Reject a column of only nulls in a dtype none of ``types`` has.

    Literal and union columns check their values one by one, which a column of only nulls
    passes whatever its dtype, while DataFrame[S] promises that the column holds those types.
    """
    if types and is_all_null(series) and not all_null_fits(series, types):
        type_names = " | ".join(getattr(t, "__name__", str(t)) for t in types)
        raise ValidationError(
            f"expected {type_names}, got {series.dtype}", column_name=col_name, check="dtype"
        )


def _check_union_values(series: pd.Series, types: tuple[Any, ...], col_name: str) -> None:
    """Reject values none of ``types`` holds, and a column of only nulls in a dtype none of
    them has."""
    _check_all_null_dtype(series, types, col_name)
    invalid_mask = _invalid_value_mask(
        series, lambda value: any(TYPE_CHECKERS[t].value(value) for t in types), null_valid=True
    )
    if invalid_mask.any():
        raise _dtype_error(series, types, col_name, invalid_mask)


def _dtype_error(
    series: pd.Series, types: tuple[Any, ...], col_name: str, invalid_mask: pd.Series
) -> ValidationError:
    samples, total_invalid = get_invalid_samples(series, invalid_mask)
    return ValidationError.new_with_samples(
        col_name,
        f"expected {' | '.join(t.__name__ for t in types)}, got {series.dtype}",
        samples,
        total_invalid,
        repr,
        check="dtype",
        failures=invalid_values(series, invalid_mask),
    )


def literal_all_null_fits(
    series: pd.Series, allowed_values: tuple[Any, ...], required: bool
) -> bool:
    """
    Whether a Literal column of only nulls is in a dtype that may hold its values. A Literal of
    values of one type is a column of that type, which takes the dtype pandas gives a column
    without values only when it is Optional, even without rows; values of several types or of
    no dtype have none to rebuild the column in.
    """
    types = literal_types(allowed_values)
    if required and len(types) == 1 and types[0] in TYPE_CHECKERS:
        return TYPE_CHECKERS[types[0]].dtype(_categories_or_self(series))
    return all_null_fits(series, types)


def _check_literal_types(
    series: pd.Series, allowed_values: tuple[Any, ...], required: bool, col_name: str
) -> None:
    """
    Reject a Literal column in a dtype none of its values' types has, as a column of those
    types (or their union) would be rejected, before its values are compared: 1.0 == 1 and
    True == 1 would let a float64 or bool column pass Literal[1].
    """
    types = literal_types(allowed_values)
    if not types or any(t not in TYPE_CHECKERS for t in types):
        # No dtype tells whether it holds such values (bytes, Enum members)
        return
    if len(types) == 1:
        if is_all_null(series):
            if literal_all_null_fits(series, allowed_values, required):
                return
            raise ValidationError(
                f"expected {types[0].__name__}, got {series.dtype}",
                column_name=col_name,
                check="dtype",
            )
        checker = TYPE_CHECKERS[types[0]]
        if checker.dtype(_categories_or_self(series)):
            return
        raise _dtype_error(
            series, types, col_name, _invalid_value_mask(series, checker.value, null_valid=True)
        )
    # As a union checks its values, which object holds of several types
    _check_union_values(series, types, col_name)


def _check_column_type(
    df: pd.DataFrame,
    col_name: str,
    column: SchemaColumn,
    schema: type,
    strict: bool,
    errors: ErrorCollector,
) -> None:
    """Check if a column has the expected type and apply validators."""
    base_type, validators, is_optional = column.base_type, column.validators, column.nullable
    col_series: pd.Series = df[col_name]  # type: ignore[assignment]

    if column.nested:
        field = nested_column_field(schema, col_name, column)
        # A List or Struct column has no fallback in float64; coerce rebuilds such a column
        if not (is_optional and _is_untyped_all_null(col_series, base_type=None)):
            check_nested_column(field, col_series, col_name, strict, errors)
        return

    if isinstance(base_type, pd.api.extensions.ExtensionDtype) or (
        isinstance(base_type, type) and issubclass(base_type, pd.api.extensions.ExtensionDtype)
    ):
        # Before the dtype, as for other columns. A dtype says nothing about nulls, so Optional
        # decides whether they are allowed.
        if not is_optional and col_series.isna().any():
            raise _null_error(col_series, col_name)
        col_dtype = col_series.dtype
        if isinstance(base_type, type):
            # A class stands for every instance of it, whatever its parameters
            matches = type(col_dtype) is base_type
            expected, got = base_type.__name__, type(col_dtype).__name__
        else:
            matches = col_dtype == base_type
            expected, got = str(base_type), str(col_dtype)
        if not matches:
            raise ValidationError(
                f"expected {expected}, got {got}", column_name=col_name, check="dtype"
            )
        apply_validators(col_series, validators, col_name, None, errors)
        return

    if get_origin(base_type) is Literal:
        allowed_values = get_args(base_type)
        null_mask = col_series.isna()
        required = not is_optional and None not in allowed_values
        if required and null_mask.any():
            raise _null_error(col_series, col_name)
        _check_literal_types(col_series, allowed_values, required, col_name)
        # isin flags nulls as not allowed, while whether nulls are allowed is decided above
        invalid_mask = ~col_series.isin(allowed_values) & ~null_mask
        if invalid_mask.any():
            samples, total_invalid = get_invalid_samples(col_series, invalid_mask)
            raise ValidationError.new_with_samples(
                col_name,
                f"expected one of {allowed_values}, got invalid values",
                samples,
                total_invalid,
                repr,
                check="literal",
                failures=invalid_values(col_series, invalid_mask),
            )
        apply_validators(col_series, validators, col_name, None, errors)
        return

    # Handle Union types (represented as tuple)
    if isinstance(base_type, tuple):
        union_types = base_type
        # Check if all types in the union are supported
        for union_type in union_types:
            if union_type not in TYPE_CHECKERS:
                raise ValidationError(f"unsupported type: {union_type}", column_name=col_name)

        # Before the types, as for other columns
        if not is_optional and col_series.isna().any():
            raise _null_error(col_series, col_name)
        _check_union_values(col_series, union_types, col_name)

        apply_validators(col_series, validators, col_name, union_types, errors)
        return

    if base_type not in TYPE_CHECKERS:
        raise ValidationError(f"unsupported type: {base_type}", column_name=col_name)

    checker = TYPE_CHECKERS[base_type]
    col_dtype = col_series.dtype

    if not is_optional and col_series.isna().any():
        raise _null_error(col_series, col_name)
    dtype_ok = checker.dtype(col_series)
    if is_optional and not dtype_ok and _is_untyped_all_null(col_series, base_type):
        # Validators reject the dtype without values (Range on object), while nulls of the
        # declared type are skipped by them as in any other Optional column.
        col_series = all_null_like(col_series, declared_dtype(base_type, column.marker, True))
    elif not dtype_ok:
        invalid_mask = _invalid_value_mask(col_series, checker.value, null_valid=True)
        samples, total_invalid = get_invalid_samples(col_series, invalid_mask)
        raise ValidationError.new_with_samples(
            col_name,
            f"expected {base_type.__name__}, got {col_dtype}",
            samples,
            total_invalid,
            repr,
            check="dtype",
            failures=invalid_values(col_series, invalid_mask),
        )
    else:
        _check_marker(col_dtype, base_type, column.marker, col_name)

    apply_validators(col_series, validators, col_name, base_type, errors)


def declared_dtype(base_type: Any, marker: DtypeMarker | None, nullable: bool) -> str:
    """The dtype of a column of a Python type, narrowed by its marker."""
    if marker is not None:
        return marker_dtype(marker, nullable)
    return (NULLABLE_TYPE_TO_DTYPE if nullable else TYPE_TO_DTYPE)[base_type]


def _check_marker(
    dtype: Any,
    base_type: Any,
    marker: DtypeMarker | None,
    col_name: str,
    label: str | None = None,
) -> None:
    """Reject a dtype of the column's type that the marker narrows away, such as int32 for Int64."""
    if marker is not None and not marker_fits(marker, dtype):
        raise ValidationError(
            f"expected {marked_type_name(base_type, marker)}, got {dtype}",
            column_name=col_name,
            check="dtype",
            label=label,
        )
