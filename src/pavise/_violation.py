"""Backend-independent description of values rejected by a validator."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pavise.validators import Custom


@dataclass
class Violation:
    """Values a validator rejected, before they are turned into a ValidationError.

    Keeping the mask separate from raising lets List and Struct columns run validators on
    flattened values and report the rows the values come from.
    """

    mask: Any  # Boolean Series of the backend, True where a value is rejected
    message: str
    format_value: Callable[[Any], str] = repr


def with_length(value: Any) -> str:
    """Format a string or list value together with its length."""
    return f"{value!r} (length: {len(value)})"


def check_name(validator: Any) -> str:
    """How a validator is named in FailureCase.check: as written in the schema."""
    # A Custom's function shows only as its address, so the message names it instead
    if isinstance(validator, Custom):
        return f"Custom({validator.message!r})"
    return repr(validator)
