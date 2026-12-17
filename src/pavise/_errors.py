"""Backend-independent handling of fail_fast: raise the first error, or all of them."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pavise._annotations import dataframe_columns
from pavise.exceptions import HIDDEN, ValidationError, ValidationErrorGroup, _as_is


class ErrorCollector:
    """Raises each ValidationError at once when failing fast, or keeps it to raise all together."""

    def __init__(self, fail_fast: bool = True):
        self.fail_fast = fail_fast
        self.errors: list[ValidationError] = []
        self.failed_columns: set[str] = set()
        # (column, path) inside List and Struct columns whose type, nulls or Literal values
        # failed, so the checks that would read those values can be left out
        self.failed_paths: set[tuple[str | None, str]] = set()

    @contextmanager
    def check(self, column: str | None = None, path: str | None = None) -> Iterator[None]:
        """
        Run a check that may raise ValidationError, keeping the error if not failing fast.

        The rest of the block is skipped after an error, so a block holds the steps of one
        check that cannot go on once one of them fails.
        """
        try:
            yield
        except ValidationError as error:
            if self.fail_fast:
                raise
            self.errors.append(error)
            if column is not None:
                self.failed_columns.add(column)
            if path is not None:
                # Keyed by column too, since column 'a.b' and field 'b' of column 'a' share a path
                self.failed_paths.add((column, path))

    def reject(
        self, error: ValidationError, column: str | None = None, path: str | None = None
    ) -> None:
        """Raise ``error`` when failing fast, or keep it as ``check`` does."""
        with self.check(column, path):
            raise error

    def path_failed(self, column: str, path: str) -> bool:
        return (column, path) in self.failed_paths

    def raise_errors(self) -> None:
        if self.errors:
            raise ValidationErrorGroup.from_errors(self.errors)


def strict_error(extra_cols: set[str]) -> ValidationError:
    """The error for columns a strict schema does not have, one failure case per column."""
    return ValidationError(
        f"Strict mode: unexpected columns {sorted(extra_cols)}",
        check="strict",
        failures=lambda: [(None, column) for column in sorted(extra_cols)],
    )


@contextmanager
def hiding_values(schema: type | None, index: str | None = None) -> Iterator[None]:
    """
    Hide the values of the schema's Sensitive columns from the ValidationError raised.

    ``index`` is the name the schema gives the index whose labels are the rows of errors,
    if the backend has one, so that the row labels are hidden when the index is Sensitive.
    """
    try:
        yield
    except ValidationError as error:
        if schema is not None:
            _hide_values(error, schema, index)
        raise


def _hide_values(error: ValidationError, schema: type, index: str | None) -> None:
    try:
        columns = dataframe_columns(schema)
    except ValidationError:
        # The schema cannot be read, so the error is about the schema and holds no values
        return
    sensitive = frozenset(name for name, column in columns.items() if column.sensitive)
    if not sensitive:
        return
    hide_rows = index is not None and index in sensitive

    def hide_keys(value: Any) -> Any:
        # The rows of DataFrame checks and keys of unique checks, by column
        if isinstance(value, dict):
            return {k: HIDDEN if k in sensitive else v for k, v in value.items()}
        return value

    def hide_row(row: Any) -> Any:
        return row if row is None else HIDDEN

    errors = error.exceptions if isinstance(error, ValidationErrorGroup) else (error,)
    for each in errors:
        if each.column_name in sensitive:
            value = _hidden
        elif each.column_name is None:
            value = hide_keys
        elif not hide_rows:
            continue
        else:
            value = _as_is
        each._hide(value, hide_row if hide_rows else _as_is)


def _hidden(value: Any) -> Any:
    return HIDDEN


def dtype_class_error(
    dtype_class: type, column: str | None, label: str | None = None, path: str | None = None
) -> ValidationError:
    """The error for a column declared with a dtype class that cannot be created as it is."""
    name = dtype_class.__name__
    return ValidationError(
        f"make_empty cannot create a {name} without its arguments; declare the column with "
        f"an instance, such as {name}(...)",
        column_name=column,
        path=path,
        label=label,
    )
