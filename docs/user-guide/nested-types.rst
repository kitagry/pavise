Nested Types
============

Columns can hold lists and structs. Write a list column as ``list[X]`` and a struct column
as a nested ``Protocol`` (or a ``TypedDict`` or dataclass, see
:ref:`typeddict-and-dataclass-structs`):

.. code-block:: python

   from typing import Protocol

   import polars as pl
   from pavise.polars import DataFrame

   class Address(Protocol):
       city: str
       zip: str

   class UserSchema(Protocol):
       tags: list[str]                     # List
       address: Address                    # Struct
       history: list[Address]              # List of Structs
       nickname: list[str | None] | None   # Optional elements in an Optional column

   df = pl.DataFrame({
       "tags": [["admin", "staff"], []],
       "address": [{"city": "Tokyo", "zip": "100-0001"}, {"city": "Osaka", "zip": "530-0001"}],
       "history": [[], [{"city": "Kyoto", "zip": "600-8001"}]],
       "nickname": [["Al", None], None],
   })
   validated_df = DataFrame[UserSchema](df)

Pavise checks each level of a nested column:

* The dtype of the column, the list elements and the struct fields
* That every field of the nested ``Protocol`` exists in the struct. Extra struct fields are
  allowed, unless ``strict=True`` is passed (see :doc:`strict-mode`)
* That the column, the list elements and the struct fields hold no nulls unless they are
  ``Optional``. A null struct row is checked as the column's value only, so the fields of a
  null struct are not reported as null
* That list elements and struct fields annotated with ``Literal`` hold only its values. Their
  dtype is that of the type of the values, or of any of them for values of several types
  (``Literal["a", 0]`` takes a list of strings or of integers)

Mark a struct field that may be absent with ``NotRequiredColumn``:

.. code-block:: python

   from pavise.types import NotRequiredColumn

   class PartialAddress(Protocol):
       city: str
       zip: NotRequiredColumn[str]

.. _typeddict-and-dataclass-structs:

TypedDict and Dataclass Structs
-------------------------------

A struct can also be described by a ``TypedDict`` or a dataclass, and the three can be nested
in each other. A ``TypedDict`` describes a struct value as Python sees it: ``Series.to_list()``
returns dicts.

In a ``TypedDict``, a key marked with ``NotRequired`` (or left unmarked in a ``total=False``
``TypedDict``) may be absent from the struct. ``NotRequiredColumn`` cannot be used in a
``TypedDict``.

Every field of a dataclass must be in the struct, including fields with a default value: a
default is for building instances, and a dataclass turned into a dict always has the field.
``Optional`` fields may hold nulls, as elsewhere. As in a ``Protocol``, ``NotRequiredColumn``
marks a field that may be absent.

.. code-block:: python

   from dataclasses import dataclass
   from typing import NotRequired, TypedDict

   class Place(TypedDict):
       city: str
       zip: NotRequired[str]   # may be absent

   @dataclass
   class Visit:
       place: Place
       note: str | None = None   # must be present, may be null

   class VisitSchema(Protocol):
       visits: list[Visit]

   df = pl.DataFrame({
       "visits": [[{"place": {"city": "Tokyo"}, "note": None}], []],
   })
   validated_df = DataFrame[VisitSchema](df)

``Custom`` on a struct receives a ``dict`` whichever kind of schema describes it.

Type checkers compare a struct column like any other column, so its type must match exactly
(see :ref:`column-types-must-match-exactly`). ``DataFrame[A]`` is accepted where
``DataFrame[B]`` is expected only when their struct columns have the same type: a struct with
only some of the fields, or with extra fields, is not accepted, and neither is ``list[X]`` for
``list[Y]`` when ``X`` and ``Y`` are different structs. Two ``TypedDict`` classes with the same
keys, value types, required keys and ``ReadOnly`` keys count as the same type, while two
dataclasses must be the same class, even when their fields are the same. pyright also requires
two ``Protocol`` classes to be the same class; mypy accepts another ``Protocol`` with the same
fields.

.. code-block:: python

   class AddressWithZip(Protocol):
       city: str
       zip: str

   class CityAddress(Protocol):
       city: str

   class ZipUser(Protocol):
       address: AddressWithZip

   class CityUser(Protocol):
       address: CityAddress

   def process_cities(df: DataFrame[CityUser]) -> None:
       pass

   zip_users: DataFrame[ZipUser] = ...
   process_cities(zip_users)  # Type error: "address" is invariant because it is mutable

To pass such a DataFrame, use the same struct schema on both sides, ``typing.cast`` it as
described in :ref:`column-types-must-match-exactly`, or, when the function only reads the
column, declare it as read-only as described next.

.. _read-only-struct-columns:

Read-only Struct Columns
------------------------

A struct column declared as a property (see :ref:`read-only-columns`) is compared
covariantly, so it accepts structs with extra fields. Pavise reads the property as a column
and still checks the fields the function needs:

.. code-block:: python

   class ReadOnlyCityUser(Protocol):
       @property
       def address(self) -> CityAddress: ...

   def read_cities(df: DataFrame[ReadOnlyCityUser]) -> None:
       pass

   zip_users = DataFrame[ZipUser](pl.DataFrame({"address": [{"city": "Tokyo", "zip": "100"}]}))
   read_cities(zip_users)  # OK: "address" is read-only

To widen the type of a field, such as ``int`` to ``float``, make the field read-only as well:
a property in a ``Protocol`` struct, or ``ReadOnly`` in a ``TypedDict`` struct (``typing``
on Python 3.13+, ``typing_extensions`` before). A mutable field is compared invariantly even
inside a read-only column. As for top-level columns, this is accepted by type checkers only:
the field is checked against its declared type at runtime.

.. code-block:: python

   from typing_extensions import ReadOnly, TypedDict

   class IntScore(TypedDict):
       value: int

   class Score(TypedDict):
       value: ReadOnly[float]

   class IntScored(Protocol):
       score: IntScore

   class Scored(Protocol):
       @property
       def score(self) -> Score: ...

   def process_scores(df: DataFrame[Scored]) -> None:
       pass

   int_scored = DataFrame[IntScored](pl.DataFrame({"score": [{"value": 1}]}))
   process_scores(int_scored)  # OK: "score" and its "value" are read-only

``list`` is invariant even in a read-only column, so ``list[AddressWithZip]`` is not accepted for
``list[CityAddress]``. Declare the column as ``Sequence[...]`` instead: Pavise reads
``collections.abc.Sequence[X]`` as the same list column as ``list[X]``, and type checkers
compare a read-only ``Sequence`` covariantly.

.. code-block:: python

   from collections.abc import Sequence

   class ZipHistory(Protocol):
       history: list[AddressWithZip]

   class CityHistory(Protocol):
       @property
       def history(self) -> Sequence[CityAddress]: ...

   def process_history(df: DataFrame[CityHistory]) -> None:
       pass

   zip_history = DataFrame[ZipHistory](
       pl.DataFrame({"history": [[{"city": "Tokyo", "zip": "100"}], []]})
   )
   process_history(zip_history)  # OK: a read-only Sequence of structs

pydantic models, ``NamedTuple`` and generic schemas such as ``Box[int]`` cannot be used as
structs, and Pavise raises ``ValidationError`` for them.

Validators
----------

Validators apply to the type they are written on. ``list[Annotated[int, Range(0, 100)]]``
checks every element, ``Annotated[list[int], MinLen(1)]`` checks the list itself, and a
validator on a field of the nested ``Protocol`` checks that field of every struct:

.. code-block:: python

   from typing import Annotated
   from pavise.exceptions import ValidationError
   from pavise.validators import Custom, MinLen, Range, Regex

   class CheckedAddress(Protocol):
       city: str
       zip: Annotated[str, Regex(r"\d{3}-\d{4}")]

   class OrderSchema(Protocol):
       scores: list[Annotated[int, Range(0, 100)]]   # each element
       items: Annotated[list[int], MinLen(1)]        # the list's length
       history: list[CheckedAddress]                 # each struct's zip

   df = pl.DataFrame({
       "scores": [[50], [50, 120]],
       "items": [[1], [2, 3]],
       "history": [[{"city": "Tokyo", "zip": "100-0001"}], []],
   })
   try:
       DataFrame[OrderSchema](df)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'scores[]': values must be in range [0, 100]

   Sample invalid values (showing first 1 of 1):
     Row 1: 120 (in [50, 120])

Each sample shows the rejected value and, in parentheses, the whole row it was found in.

On a list itself, only ``MinLen`` and ``MaxLen`` (which check the number of elements) and
``Custom`` can be used. On a struct itself, only ``Custom`` can be used. ``Custom`` receives the
row's value as a Python ``list`` or ``dict``:

.. code-block:: python

   class TotalSchema(Protocol):
       items: Annotated[list[int], Custom(lambda items: sum(items) <= 10, "sum must be <= 10")]

``Unique`` cannot be used inside list and struct columns, since it would be unclear whether
values must be unique within a list or across rows. Pavise raises ``ValidationError`` for these
when it checks the schema, instead of skipping them silently.

``@dataframe_check`` checks run on whole DataFrames, so checks attached to a ``Protocol``,
``TypedDict`` or dataclass used as a struct are not run on the struct values. They still run
when the ``Protocol`` is used as a DataFrame schema itself.

Supported Dtypes
----------------

.. list-table::
   :header-rows: 1

   * - Annotation
     - polars
     - pandas
   * - ``list[X]``
     - ``pl.List`` or ``pl.Array``
     - ``pd.ArrowDtype`` of a pyarrow list, large list or fixed size list
   * - Nested ``Protocol``, ``TypedDict`` or dataclass
     - ``pl.Struct``
     - ``pd.ArrowDtype`` of a pyarrow struct

A list whose element dtype is ``Null`` (for example ``pl.List(pl.Null)``, which polars infers
from empty lists) is accepted for any element type. A column whose own dtype is ``Null``
passes only an ``Optional`` list or struct column, as for other columns.

pandas supports nested columns only as ``pd.ArrowDtype`` (pyarrow is required). An ``object``
column holding Python lists or dicts is rejected:

.. example-setup

   import pandas as pd

.. code-block:: python

   from pavise.pandas import DataFrame as PandasDataFrame
   from pavise.exceptions import ValidationError

   class TagsSchema(Protocol):
       tags: list[str]

   try:
       PandasDataFrame[TagsSchema](pd.DataFrame({"tags": [["a"], ["b"]]}))
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'tags': expected list[str], got object
     (pavise checks list and struct columns only with pd.ArrowDtype, e.g. dtype=pd.ArrowDtype(pa.list_(pa.string())))

Store the column as ``pd.ArrowDtype`` instead:

.. code-block:: python

   import pyarrow as pa

   df = pd.DataFrame(
       {"tags": pd.Series([["a"], ["b"]], dtype=pd.ArrowDtype(pa.list_(pa.string())))}
   )
   validated_df = PandasDataFrame[TagsSchema](df)

Error Messages
--------------

An error inside a nested column names where it is, with ``[]`` for list elements and
``.name`` for struct fields. ``ValidationError.column_name`` stays the column's name, and
``ValidationError.path`` holds the path:

.. code-block:: python

   class HistorySchema(Protocol):
       history: list[Address]

   df = pl.DataFrame({"history": [[{"city": "Tokyo", "zip": 1000001}]]})
   try:
       DataFrame[HistorySchema](df)
   except ValidationError as e:
       print(e)
       print(e.column_name, e.path)

Output:

.. example-output

.. code-block:: text

   Column 'history[].zip': expected str, got Int64
   history history[].zip

Null values show the whole row they are found in:

.. code-block:: python

   df = pl.DataFrame({"tags": [["a", None], ["b"], [None]]})
   try:
       DataFrame[UserSchema](df.with_columns(
           address=pl.struct(city=pl.lit("Tokyo"), zip=pl.lit("100-0001")),
           history=pl.lit([], dtype=pl.List(pl.Struct({"city": pl.Utf8, "zip": pl.Utf8}))),
           nickname=pl.lit(None),
       ))
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'tags[]': is non-optional but contains null values

   Sample invalid values (showing first 2 of 2):
     Row 0: ['a', None]
     Row 2: [None]

A missing struct field:

.. code-block:: python

   class AddressSchema(Protocol):
       address: Address

   df = pl.DataFrame({"address": [{"city": "Tokyo"}]})
   try:
       DataFrame[AddressSchema](df)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'address': missing struct field 'zip' (found fields: ['city'])

Dtype Annotations
-----------------

Nested dtypes can also be written as dtype instances, which must then match exactly:

.. code-block:: python

   class DtypeSchema(Protocol):
       tags: pl.List(pl.Utf8)
       pair: pl.Array(pl.Int64, 2)

   df = pl.DataFrame({
       "tags": [["a"]],
       "pair": pl.Series([[1, 2]], dtype=pl.Array(pl.Int64, 2)),
   })
   validated_df = DataFrame[DtypeSchema](df)

For pandas, use ``pd.ArrowDtype(...)`` instances such as
``pd.ArrowDtype(pa.list_(pa.string()))``.
