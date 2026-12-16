"""Custom exceptions for pavise."""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Final, Self, cast

# The (row, value) pairs an error failed on, computed only when failure_cases is read: they
# hold every failing row, which can be many more than the samples in the message.
Failures = Callable[[], Iterable[tuple[Any, Any]]]

# Gives what an error shows for a value or row label: the value itself, or HIDDEN
Shown = Callable[[Any], Any]


class _Hidden(enum.Enum):
    # An enum member, so it stays the same object when pickled
    HIDDEN = "<hidden>"

    def __repr__(self) -> str:
        return "<hidden>"

    def __str__(self) -> str:
        return "<hidden>"


HIDDEN: Final = _Hidden.HIDDEN
"""
Given in place of a value of a ``Sensitive`` column, and of a row label of a ``Sensitive``
index, in ``ValidationError.invalid_samples`` and ``FailureCase``. Messages show it as
``<hidden>``.
"""


def _as_is(value: Any) -> Any:
    return value


def _render_samples(
    base_message: str,
    samples: list[tuple[Any, ...]],
    total_invalid: int,
    format_value: Callable[[Any], str],
) -> str:
    msg = base_message
    # A dtype mismatch can reject a column whose values all pass the per-value check
    if total_invalid > 0:
        msg += f"\n\nSample invalid values (showing first {len(samples)} of {total_invalid}):"
        msg += "".join(
            # A hidden value cannot be formatted, such as with its length
            f"\n  Row {idx}: {val if val is HIDDEN else format_value(val)}"
            for idx, val in samples
        )
    return msg


def _render_duplicate_keys(
    columns: tuple[str, ...],
    duplicates: list[tuple[dict[str, Any], list[Any], int]],
    total_keys: int,
) -> str:
    noun = "key" if total_keys == 1 else "keys"
    msg = f"Columns {columns!r} must be unique, found {total_keys} duplicate {noun}"
    msg += f"\n\nSample duplicate keys (showing first {len(duplicates)} of {total_keys}):"
    for key, rows, row_count in duplicates:
        shown = ", ".join(repr(row) for row in rows)
        if row_count > len(rows):
            msg += f"\n  {key!r}: rows [{shown}, ...] ({row_count} rows)"
        else:
            msg += f"\n  {key!r}: rows [{shown}]"
    return msg


class PaviseError(Exception):
    """Base exception for all pavise errors."""


# Kept for backward compatibility with code written against the old project name.
PatrolError = PaviseError


@dataclass(frozen=True)
class FailureCase:
    """
    One failure of a validation check, in a form programs can read.

    Attributes:
        column: The column that failed (``__index__`` for the index of a pandas DataFrame),
            or None for a check of the whole DataFrame
        path: Where inside a List or Struct column the failure is, e.g. ``history[].zip``
            (None for a failure of the column itself)
        check: The check that failed: a validator as written in the schema, such as
            ``"Ge(value=0)"``, or one of ``"missing"``, ``"duplicate_column"``, ``"dtype"``,
            ``"nullable"``, ``"literal"``, ``"strict"``, ``"index_name"``, ``"coerce"``,
            ``"unique_key('user_id', 'date')"``, ``"dataframe_check('name')"`` and
            ``"schema"`` (the schema cannot be applied, such as an unsupported type)
        row: The row that failed: the index label on pandas, the row number on polars.
            None for a failure of the whole column or DataFrame
        value: The value that failed, or None for a failure of the whole column or DataFrame

    ``row`` and ``value`` are ``HIDDEN`` where they come from a ``Sensitive`` column or index.
    """

    column: str | None
    path: str | None
    check: str
    row: Any = None
    value: Any = None


class ValidationError(PaviseError):
    """
    Raised when DataFrame validation fails.

    Attributes:
        message: Human-readable error message
        column_name: Name of the column that failed validation (if applicable)
        path: Where inside a List or Struct column the failure is, e.g. ``history[].zip``
            (None for a failure of the column itself)
        invalid_samples: List of (row_index, value) tuples showing sample invalid values
        check: The check that failed, as in FailureCase.check
    """

    def __init__(
        self,
        base_message: str,
        column_name: str | None = None,
        invalid_samples: list[tuple[Any, ...]] | None = None,
        path: str | None = None,
        *,
        check: str = "schema",
        failures: Failures | None = None,
        label: str | None = None,
    ):
        self.column_name = column_name
        self.path = path
        self._label = label
        super().__init__(self._labeled(base_message))
        self._base_message = base_message
        self.invalid_samples = invalid_samples or []
        self.check = check
        self._failures = failures
        self._failure_cases: list[FailureCase] | None = None
        # Gives the message again with the values and row labels shown as the functions
        # give them, to hide them; None for a message that shows neither
        self._render: Callable[[Shown, Shown], str] | None = None

    def _labeled(self, base_message: str) -> str:
        # An explicit label names what is not a column, such as the index of a pandas DataFrame
        shown = self._label
        if shown is None and (self.path or self.column_name):
            shown = f"Column '{self.path or self.column_name}'"
        return f"{shown}: {base_message}" if shown else base_message

    @property
    def failure_cases(self) -> list[FailureCase]:
        """
        Every failure as a FailureCase: one per failing row, or a single one with no row for
        a failure of the whole column or DataFrame.

        Unlike ``invalid_samples``, every failing row is included, not just a sample.
        """
        if self._failure_cases is None:
            failures = [] if self._failures is None else self._failures()
            self._failure_cases = [
                FailureCase(self.column_name, self.path, self.check, row, value)
                for row, value in failures
            ]
            # A dtype mismatch can reject a column whose values all pass on their own
            if not self._failure_cases:
                self._failure_cases = [FailureCase(self.column_name, self.path, self.check)]
            # The rows are kept, so the data they were read from need not be
            self._failures = None
        return self._failure_cases

    def __reduce__(self) -> Any:
        # failures reads the rows from the data, which is neither picklable nor wanted in
        # the pickle, so the failure cases are taken along instead
        self.failure_cases  # noqa: B018
        cls, args, *rest = super().__reduce__()
        if rest and isinstance(rest[0], dict):
            # A function, which cannot be pickled, and only needed while validating
            rest[0] = {name: v for name, v in rest[0].items() if name != "_render"}
        return (cls, args, *rest)

    def _with_path(self, path: str | None) -> Self:
        """The same error reported at ``path`` inside its List or Struct column."""
        error = type(self)(
            self._base_message,
            self.column_name,
            self.invalid_samples,
            path=path,
            check=self.check,
            failures=self._failures,
            label=self._label,
        )
        error._render = self._render
        return error

    def _hide(self, value: Shown, row: Shown) -> None:
        """
        Show each value and row label as ``value`` and ``row`` give it, in the message,
        ``invalid_samples`` and ``failure_cases``.

        The error is changed in place rather than replaced, so that no error holding the
        values is left as its context.
        """
        self.invalid_samples = [(row(r), value(v)) for r, v in self.invalid_samples]
        render = self._render
        if render is not None:
            self._base_message = render(value, row)
            self.args = (self._labeled(self._base_message),)
            self._render = lambda v, r: render(lambda x: v(value(x)), lambda x: r(row(x)))
        failures = self._failures
        if failures is not None:
            self._failures = lambda: [(row(r), value(v)) for r, v in failures()]
        if self._failure_cases is not None:
            self._failure_cases = [
                # A failure of the whole column has no value to hide
                case
                if case.row is None and case.value is None
                else dataclasses.replace(case, row=row(case.row), value=value(case.value))
                for case in self._failure_cases
            ]

    @classmethod
    def new_with_samples(
        cls,
        col_name: str | None,
        base_message: str,
        samples: list[tuple[Any, ...]],
        total_invalid: int,
        format_value: Callable[[Any], str] = repr,
        path: str | None = None,
        *,
        check: str = "schema",
        failures: Failures | None = None,
        label: str | None = None,
    ) -> Self:
        """
        Create a ValidationError with a formatted message including sample invalid values.
        Args:
            col_name: Column name, or None for DataFrame-level checks
            base_message: Base error message (e.g., "values must be in range [0, 150]")
            samples: List of (index, value) tuples
            total_invalid: Total number of invalid values
            format_value: Optional function to format values (default: repr)
            path: Where inside a List or Struct column the invalid values are
            check: The check that failed, as in FailureCase.check
            failures: Gives the (row, value) pair of every invalid value when called
            label: How the message names where the values are, if not as the column

        Returns:
        Formatted error message
        """

        def render(value: Shown, row: Shown) -> str:
            shown = [(row(r), value(v)) for r, v in samples]
            return _render_samples(base_message, shown, total_invalid, format_value)

        error = cls(
            render(_as_is, _as_is),
            column_name=col_name,
            invalid_samples=samples,
            path=path,
            check=check,
            failures=failures,
            label=label,
        )
        error._render = render
        return error

    @classmethod
    def new_with_duplicate_keys(
        cls,
        columns: tuple[str, ...],
        duplicates: list[tuple[dict[str, Any], list[Any], int]],
        total_keys: int,
        failures: Failures | None = None,
    ) -> Self:
        """
        Create a ValidationError for a failed ``@unique`` check.

        Args:
            columns: Key columns of the check
            duplicates: Sample duplicate keys as (key, sample row labels, number of rows)
            total_keys: Total number of duplicate keys
            failures: Gives the (row label, key) pair of every duplicated row when called

        ``invalid_samples`` holds a (row label, key) tuple for each sample row.
        """
        samples: list[tuple[Any, ...]] = [(row, key) for key, rows, _ in duplicates for row in rows]
        check = f"unique_key({', '.join(map(repr, columns))})"

        def render(value: Shown, row: Shown) -> str:
            shown = [(value(key), [row(r) for r in rows], count) for key, rows, count in duplicates]
            return _render_duplicate_keys(columns, shown, total_keys)

        error = cls(render(_as_is, _as_is), invalid_samples=samples, check=check, failures=failures)
        error._render = render
        return error


# Named after ExceptionGroup, which it is, rather than with the Error suffix N818 expects
class ValidationErrorGroup(ExceptionGroup[ValidationError], ValidationError):  # noqa: N818
    """
    Raised with every validation failure when validation runs with ``fail_fast=False``.

    It is a ValidationError, so ``except ValidationError`` catches it as before, and an
    ExceptionGroup of the failures, so ``except* ValidationError`` and ``exceptions`` give
    them one by one.
    """

    def __new__(cls, message: str, exceptions: Sequence[ValidationError]) -> Self:
        return super().__new__(cls, message, exceptions)

    def __init__(self, message: str, exceptions: Sequence[ValidationError]):
        # ValidationError.__init__ would replace the args ExceptionGroup is pickled with
        self._base_message = message
        self.column_name = None
        self.path = None
        self.invalid_samples = []
        self.check = "group"

    @classmethod
    def from_errors(cls, errors: Sequence[ValidationError]) -> Self:
        """Group the errors under a message listing the first line of each."""
        noun = "error" if len(errors) == 1 else "errors"
        lines = [f"{len(errors)} validation {noun}"]
        lines.extend("  " + str(error).partition("\n")[0] for error in errors)
        return cls("\n".join(lines), errors)

    @property
    def exceptions(self) -> tuple[ValidationError, ...]:
        """The errors, one per failure; pavise never nests a group in another."""
        return cast(tuple[ValidationError, ...], super().exceptions)

    @property
    def failure_cases(self) -> list[FailureCase]:
        """The failure cases of every error, in order."""
        return [case for error in self.exceptions for case in error.failure_cases]

    def __reduce__(self) -> Any:
        # ExceptionGroup pickles the errors, which take their failure cases along
        return ExceptionGroup.__reduce__(self)

    def __str__(self) -> str:
        # The message already counts the errors that ExceptionGroup would count again
        return self.message

    def derive(self, excs: Sequence[ValidationError]) -> Self:  # pyright: ignore[reportIncompatibleMethodOverride]
        return type(self).from_errors(excs)
