"""Pavise: DataFrame validation library using Python Protocol for structural subtyping."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pavise")
except PackageNotFoundError:
    # Imported straight from src/ without installing the package.
    __version__ = "0.0.0"

__all__ = ["columns"]


def columns(schema: type) -> tuple[str, ...]:
    """
    The names of the columns of ``schema``, as validation reads them.

    Columns inherited from a base schema come first, then the schema's own in the order they
    are declared. Read-only ``property`` columns and ``NotRequiredColumn`` columns are
    included; ``ClassVar`` members and the pandas index (``__index__``) are not. polars has no
    index and validates ``__index__`` as a column, so add it back for a polars schema that
    declares it.

    Raises:
        ValidationError: If the schema has a member no column can be, as validating would
        NameError: If an annotation names a type that is not defined yet, as validating would
    """
    from pavise._annotations import column_names

    return column_names(schema)
