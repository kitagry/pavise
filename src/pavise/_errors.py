"""Backend-independent handling of fail_fast: raise the first error, or all of them."""

from collections.abc import Iterator
from contextlib import contextmanager

from pavise.exceptions import ValidationError, ValidationErrorGroup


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
