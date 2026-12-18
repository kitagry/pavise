Basic Usage
===========

This page covers the fundamental concepts and usage patterns of Pavise.

Design Philosophy
-----------------

Pavise is designed with these principles:

1. **Type-first design**: Leverage Python's type system for DataFrame validation
2. **Structural subtyping**: Use Protocol for flexible schema definitions
3. **Optional runtime validation**: Type checking is free, validation is opt-in
4. **Detailed error messages**: Help users quickly identify and fix issues

Type Checking vs Runtime Validation
------------------------------------

Type Checking Only
~~~~~~~~~~~~~~~~~~

For internal functions, use type annotations without runtime overhead:

.. code-block:: python

   from typing import Protocol
   from pavise.pandas import DataFrame

   class UserSchema(Protocol):
       user_id: int
       name: str

   def internal_processing(df: DataFrame[UserSchema]) -> DataFrame[UserSchema]:
       # No validation, just type hints
       # Type checker ensures schema compliance
       return df

Each annotation of the ``Protocol`` is a column, except a ``ClassVar``, which is not a column
(as in a :ref:`dataclass schema <typeddict-and-dataclass-schemas>`).

Runtime Validation
~~~~~~~~~~~~~~~~~~

At system boundaries (loading from CSV, database, API), validate explicitly:

.. example-setup

   with open("users.csv", "w") as f:
       f.write("user_id,name\n1,Alice\n2,Bob\n")

.. code-block:: python

   import pandas as pd
   from pavise.pandas import DataFrame

   # Load data from external source
   raw_df = pd.read_csv("users.csv")

   # Validate at boundary
   validated_df = DataFrame[UserSchema](raw_df)

   # Now pass to internal functions with confidence
   result = internal_processing(validated_df)

Covariance and Structural Subtyping
------------------------------------

Pavise uses covariant type parameters, allowing schemas with more columns to be used where fewer are expected:

.. code-block:: python

   class MinimalSchema(Protocol):
       user_id: int

   class ExtendedSchema(Protocol):
       user_id: int
       name: str
       age: int

   def process_minimal(df: DataFrame[MinimalSchema]) -> None:
       pass

   extended_df: DataFrame[ExtendedSchema] = ...
   process_minimal(extended_df)  # OK: ExtendedSchema is compatible

.. _column-types-must-match-exactly:

Column Types Must Match Exactly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Extra columns are fine, but the types of the shared columns must be the same. A column is a
mutable attribute of the ``Protocol``, and type checkers compare mutable attributes as
invariant: something that can be assigned ``float`` cannot stand in for an ``int`` attribute,
and the other way around. So none of these are accepted:

* ``int`` where ``float`` is expected
* ``int`` where ``int | None`` is expected
* A struct with extra fields where a struct with fewer fields is expected, or, with pyright,
  another ``Protocol`` with the same fields (see :doc:`nested-types`)
* ``list[X]`` where ``list[Y]`` is expected, unless ``X`` and ``Y`` are the same type (``list``
  is invariant too)

.. code-block:: python

   class IntScore(Protocol):
       score: int

   class OptionalScore(Protocol):
       score: int | None

   def process_scores(df: DataFrame[OptionalScore]) -> None:
       pass

   int_scores: DataFrame[IntScore] = ...
   process_scores(int_scores)  # Type error: "score" is invariant because it is mutable

When the schemas come from different places, either use the same schema on both sides
(import it from the module that produces the DataFrame), or tell the type checker with
``typing.cast`` that the columns are compatible:

.. code-block:: python

   from typing import cast

   process_scores(cast(DataFrame[OptionalScore], int_scores))

``cast`` does not validate anything; validate the DataFrame at runtime if you are not sure.

Runtime validation is as strict: an ``int`` column rejects bools and a ``float`` column
rejects integers, also as members of a union (``int | str`` rejects ``True``, ``float | str``
rejects ``1``). With polars, a ``date`` column rejects datetimes, also in a union
(``date | str`` rejects ``datetime(2024, 1, 1)``); pandas has no date dtype of its own, so
a pandas ``date`` column also takes ``datetime64`` columns and datetimes.
``DataFrame[Schema].coerce`` converts an integer column to a ``float`` column and a column of
naive datetimes at midnight to a ``date`` column, but leaves union columns as they are; convert
those yourself, such as with ``df.astype({"v": float})``.

.. _read-only-columns:

Read-only Columns
~~~~~~~~~~~~~~~~~

A function that only reads a column can declare it as a ``property``. Type checkers compare a
read-only attribute covariantly, so a DataFrame whose column has a narrower type is accepted:
``int`` where ``float`` or ``int | None`` is expected, and a struct with extra fields where a
struct with fewer fields is expected.

.. code-block:: python

   class IntScore(Protocol):
       score: int

   class ReadOnlyOptionalScore(Protocol):
       @property
       def score(self) -> int | None: ...

   def process_scores(df: DataFrame[ReadOnlyOptionalScore]) -> None:
       pass

   int_scores = DataFrame[IntScore](pd.DataFrame({"score": [1, 2]}))
   process_scores(int_scores)  # OK: "score" is read-only

This is a rule of type checkers only. At runtime a column is checked against the type it is
declared with, read-only or not: validating ``int_scores`` again with a schema whose read-only
``score`` is a ``float`` raises ``ValidationError``, as the column holds integers. A function
that validates what it receives converts such columns first with
``DataFrame[Schema].coerce(df)`` (see :ref:`coercing-to-schema-types`):

.. code-block:: python

   class ReadOnlyFloatScore(Protocol):
       @property
       def score(self) -> float: ...

   def mean_score(df: DataFrame[ReadOnlyFloatScore]) -> float:
       scores = DataFrame[ReadOnlyFloatScore].coerce(df)  # int64 -> float64, then validated
       return float(scores["score"].mean())

   mean_score(int_scores)

At runtime a property is a column like an annotated attribute: its type, validators included,
is taken from the return annotation, so ``DataFrame[ReadOnlyOptionalScore](df)`` raises
``ValidationError`` when ``score`` is missing or is not an integer column. A property without
a return annotation, or with a setter, raises ``ValidationError``. In a dataclass schema a
property is computed from the fields and is not a column.

Struct and list columns can be read-only too; :ref:`read-only-struct-columns` shows how to
accept structs with extra fields and lists of them.

Any other member of a ``Protocol`` schema, such as a method, a ``functools.cached_property``,
a ``classmethod`` or an attribute assigned without an annotation, raises ``ValidationError``:
type checkers would require it of every schema passed in, but no column can provide it.
Dunder methods such as ``__repr__`` are allowed.

`PEP 767 <https://peps.python.org/pep-0767/>`_ proposes ``ReadOnly`` for attributes of a
``Protocol``. Once type checkers support it, Pavise will accept ``ReadOnly[...]`` column
annotations as another way to write a read-only column.

.. _integer-widths-and-time-zones:

Integer Widths and Time Zones
-----------------------------

An ``int`` column accepts integers of any width (``int8`` to ``int64``, unsigned too) and a
``datetime`` column accepts datetimes with or without a time zone. To require one width or
whether a time zone is set, use the types of ``pavise.types``:

* ``Int8``, ``Int16``, ``Int32`` and ``Int64`` accept signed integers of that width only:
  ``int64``, pandas' ``Int64`` and ``int64[pyarrow]``, or polars' ``Int64`` for ``Int64``
* ``NaiveDatetime`` accepts datetimes without a time zone, and ``AwareDatetime`` datetimes with
  one (any time zone), in any time unit

They are short for ``Annotated[int, Bits(64)]``, ``Annotated[datetime, Naive()]`` and
``Annotated[datetime, Aware()]``, which can be written with validators as other ``Annotated``
columns. Whether a column may hold nulls is still decided by ``| None``:

.. code-block:: python

   from datetime import datetime
   from typing import Annotated, Protocol

   import pandas as pd
   from pavise.pandas import DataFrame
   from pavise.types import Int32, Int64, NaiveDatetime
   from pavise.validators import Ge

   class Orders(Protocol):
       order_id: Int64
       quantity: Annotated[Int32, Ge(0)] | None
       ordered_at: NaiveDatetime

   df = pd.DataFrame({
       "order_id": pd.Series([1, 2], dtype="int64"),
       "quantity": pd.Series([3, None], dtype="Int32"),
       "ordered_at": [datetime(2024, 1, 1), datetime(2024, 1, 2)],
   })
   orders = DataFrame[Orders](df)

.. example-raises: ValidationError

.. code-block:: python

   DataFrame[Orders](df.astype({"order_id": "int32"}))
   # ValidationError: Column 'order_id': expected int (Bits(64)), got int32

To type checkers the columns are still ``int`` and ``datetime``, so a ``DataFrame[Orders]``
can be passed where a schema declaring ``order_id: int`` is expected, and the other way around.

``DataFrame[Schema].coerce`` converts integers (and floats holding integers) to the declared
width, reporting the values that do not fit, but never adds or drops a time zone, as that would
change what the values mean. ``make_empty()`` and the hypothesis strategies give an
``AwareDatetime`` column UTC.

The types cannot be used inside list and struct columns or in unions yet. Unsigned integers
are written with the backend's dtype, such as ``pd.UInt64Dtype`` or ``pl.UInt64``.

Backend Selection
-----------------

pandas Backend
~~~~~~~~~~~~~~

.. example-setup

   import polars as pl

   pandas_df = pd.DataFrame({"user_id": [1], "name": ["Alice"]})
   polars_df = pl.DataFrame({"user_id": [1], "name": ["Alice"]})

.. code-block:: python

   from pavise.pandas import DataFrame

   validated_df = DataFrame[UserSchema](pandas_df)

polars Backend
~~~~~~~~~~~~~~

.. code-block:: python

   from pavise.polars import DataFrame

   validated_df = DataFrame[UserSchema](polars_df)

The API is identical across backends, but they validate against their respective type systems.

Handling Optional Columns
--------------------------

Nullable Columns
~~~~~~~~~~~~~~~~

Use ``Optional[T]`` for nullable columns:

.. code-block:: python

   from typing import Optional

   class UserSchema(Protocol):
       user_id: int
       name: str
       age: Optional[int]  # Allows None values

Note: In pandas, nullable integers are stored as ``float64`` when they contain nulls.
In polars, all types are nullable by default.

A column holding only nulls (or no rows) passes an ``Optional[T]`` column of a single type
(such as ``Optional[str]``, ``Optional[datetime]`` or ``Optional[list[str]]``) only in the
dtype the backend gives a column without values: ``object`` with pandas (or ``float64`` for an
``Optional[int]`` or ``Optional[float]`` column, as pandas stores integers with nulls as
``float64``), and ``Null`` with polars. In any other dtype, such as ``float64`` for an
``Optional[str]`` column, ``Float64`` from a database reader or ``datetime64`` for an
``Optional[int]`` column, it fails: ``DataFrame[Schema]`` promises the type of each column, and
code reading ``df["name"].str`` would break on such a column. A polars ``LazyFrame[Schema]``
is checked by its dtypes alone when it is created, so it rejects a ``Null`` column, which
``DataFrame[Schema]`` accepts; collect it first.

A ``Literal`` column follows the same rule for the type of its values (``str`` for
``Literal["a", "b"]``). A union column such as ``Optional[int | str]`` accepts a column of
only nulls in the dtype the backend gives a column without values (``float64`` too if a
member is ``int`` or ``float``, and ``Object`` too with polars) or in the dtype of any of its
members, such as ``Int64``. A pandas ``category`` column is read by the dtype of its
categories, and a polars ``Categorical`` or ``Enum`` column passes where ``str`` does.
A ``Literal`` of values pavise has no dtype for, such as ``bytes`` or ``Enum`` members,
accepts a column of only nulls in any dtype.

A required column of a single type passes only in a dtype of its type, even without rows,
list and struct columns and ``Literal`` columns of values of one type (such as
``Literal[1, 2]``) included: ``pl.DataFrame({"tags": []})`` gives ``tags`` the dtype
``Null``, which fails a ``list[str]`` column as it fails an ``int`` one.
``DataFrame[Schema].coerce`` rebuilds such a column in the declared dtype.

When a reader can give a column of only nulls a dtype of its own, as ``pd.read_csv`` gives
an empty column ``float64`` and a database reader may give a text column ``Float64``, use
``DataFrame[Schema].coerce``, which rebuilds such a column in the declared type:

.. code-block:: python

   import io
   from typing import Optional, Protocol

   import pandas as pd
   from pavise.pandas import DataFrame

   class Contact(Protocol):
       user_id: int
       email: Optional[str]

   df = pd.read_csv(io.StringIO("user_id,email\n1,\n2,\n"))  # email is float64
   contacts = DataFrame[Contact].coerce(df)  # email becomes an object column of None

Optional Columns
~~~~~~~~~~~~~~~~

Use ``NotRequiredColumn[T]`` for columns that may not exist in the DataFrame:

.. example-raises: ValidationError

.. code-block:: python

   from typing import Optional
   from pavise.pandas import DataFrame, NotRequiredColumn

   class UserSchema(Protocol):
       user_id: int
       name: str
       age: NotRequiredColumn[int]  # Column can be missing
       email: NotRequiredColumn[Optional[str]]  # Column can be missing, or contain None

   # Valid: age column is missing
   df1 = pd.DataFrame({"user_id": [1], "name": ["Alice"]})
   validated_df1 = DataFrame[UserSchema](df1)  # OK

   # Valid: age column is present
   df2 = pd.DataFrame({"user_id": [1], "name": ["Alice"], "age": [25]})
   validated_df2 = DataFrame[UserSchema](df2)  # OK

   # Invalid: age column is present but has wrong type
   df3 = pd.DataFrame({"user_id": [1], "name": ["Alice"], "age": ["invalid"]})
   DataFrame[UserSchema](df3)  # ValidationError

Key differences:

* ``Optional[T]``: Column must exist, but can contain ``None`` values
* ``NotRequiredColumn[T]``: Column can be missing, but if present, must have type ``T`` (no ``None`` allowed)
* ``NotRequiredColumn[Optional[T]]``: Column can be missing, and if present, can contain ``None`` values

.. _typeddict-and-dataclass-schemas:

TypedDict and Dataclass Schemas
-------------------------------

A schema can also be a ``TypedDict`` or a dataclass, so that the type of a row
(``df.to_dict("records")`` in pandas, ``df.to_dicts()`` in polars) can describe the whole
DataFrame. They follow the same rules as :ref:`TypedDict and dataclass structs
<typeddict-and-dataclass-structs>`:

* In a ``TypedDict``, a key marked with ``NotRequired`` (or left unmarked in a ``total=False``
  ``TypedDict``) is a column that may be missing. ``NotRequiredColumn`` cannot be used in a
  ``TypedDict``.
* The columns of a dataclass are its fields: ``ClassVar`` and ``InitVar`` are not columns.
  Every field must be present, including fields with a default value. ``NotRequiredColumn``
  marks a column that may be missing, as in a ``Protocol``.

.. code-block:: python

   from dataclasses import dataclass
   from typing import ClassVar, NotRequired, TypedDict

   import pandas as pd

   from pavise.pandas import DataFrame

   class UserRow(TypedDict):
       user_id: int
       email: NotRequired[str]   # may be missing

   @dataclass
   class Event:
       event_id: int
       note: str | None = None   # must be present, may be null
       source: ClassVar[str] = "web"   # not a column

   DataFrame[UserRow](pd.DataFrame({"user_id": [1]}))
   DataFrame[Event](pd.DataFrame({"event_id": [1], "note": [None]}))

A dataclass can declare unique keys and checks with ``UniqueKeys`` and ``Checked`` (see
:doc:`dataframe-checks`). A ``TypedDict`` cannot have them as bases, so use
``@dataframe_check`` for a ``TypedDict``, or a ``Protocol`` or dataclass when the constraints
should be part of the type.

Type checkers compare these schemas by their own rules:

* A ``TypedDict`` with more keys is accepted where one with fewer keys is expected, but a
  required key does not match a ``NotRequired`` one, and a ``TypedDict`` does not match a
  ``Protocol``.
* A dataclass is accepted where one of its base classes or a ``Protocol`` with the same
  columns is expected, but not where another dataclass with the same fields is expected.

Supported Types
---------------

Basic Types
~~~~~~~~~~~

* ``int``: Integer values
* ``float``: Floating point values
* ``str``: String values
* ``bool``: Boolean values

Datetime Types
~~~~~~~~~~~~~~

* ``datetime.datetime``: Date and time values
* ``datetime.date``: Date-only values
* ``datetime.timedelta``: Time duration values

Generic Types
~~~~~~~~~~~~~

* ``Optional[T]``: Nullable types (see "Handling Optional Columns" above)
* ``Literal[...]``: Restricts values to specific literals

The ``Literal`` type is useful for columns that should only contain specific values:

.. example-raises: ValidationError

.. code-block:: python

   from typing import Literal, Protocol

   class OrderSchema(Protocol):
       order_id: int
       status: Literal["pending", "approved", "rejected"]
       priority: Literal[1, 2, 3]

   # Valid data
   df = pd.DataFrame({
       "order_id": [1, 2, 3],
       "status": ["pending", "approved", "rejected"],
       "priority": [1, 2, 3]
   })
   validated_df = DataFrame[OrderSchema](df)  # OK

   # Invalid data
   df_invalid = pd.DataFrame({
       "order_id": [1],
       "status": ["invalid"],  # Not in Literal values
       "priority": [1]
   })
   DataFrame[OrderSchema](df_invalid)  # ValidationError

A ``Literal`` column is checked as a column of the type of its values before its values are
compared, so ``Literal[1, 2, 3]`` takes the dtypes an ``int`` column takes. A ``float64``
column of ``[1.0, 2.0]`` or a ``bool`` column fails, though ``1.0 == 1`` and ``True == 1``,
and so does an ``object`` column of Python ints with pandas, as for an ``int`` column. A
``Literal`` of values of several types, such as ``Literal["a", 0]``, takes what the union
``str | int`` takes. A pandas ``category`` column is read by the dtype of its categories, and
a polars ``Categorical`` or ``Enum`` column passes where ``str`` does. Use
``DataFrame[Schema].coerce`` to convert a column such as ``float64`` to the type of the
values of a ``Literal`` of one type:

.. code-block:: python

   class PrioritySchema(Protocol):
       priority: Literal[1, 2, 3]

   df = pd.DataFrame({"priority": [1.0, 2.0]})
   validated_df = DataFrame[PrioritySchema].coerce(df)  # priority is int64

pandas ExtensionDtype
~~~~~~~~~~~~~~~~~~~~~

pandas-specific extension dtypes can be used directly:

.. code-block:: python

   import pandas as pd

   class Schema(Protocol):
       category: pd.CategoricalDtype
       value: pd.Int64Dtype

polars DataType
~~~~~~~~~~~~~~~

polars-specific data types can be used directly:

.. code-block:: python

   import polars as pl

   class Schema(Protocol):
       category: pl.Categorical
       value: pl.Int64

.. _coercing-to-schema-types:

Coercing to the Schema's Types
------------------------------

``DataFrame[Schema](df)`` only checks the types. When a column holds the right values in
another dtype, such as whole numbers stored as float64 after a ``merge`` and ``fillna``,
``DataFrame[Schema].coerce(df)`` converts it to the schema's type and then validates the
result as usual:

.. code-block:: python

   from typing import Optional, Protocol

   import pandas as pd
   from pavise.pandas import DataFrame

   class Schema(Protocol):
       a: int
       b: Optional[int]

   coerced = DataFrame[Schema].coerce(pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, None]}))
   print(coerced.dtypes.to_dict())

.. example-output

.. code-block:: text

   {'a': dtype('int64'), 'b': Int64Dtype()}

Only conversions that keep every value are made. A column is converted only if
converting it back gives the same values, so ``1.5`` is not turned into ``1``:

.. example-raises: ValidationError

.. code-block:: python

   DataFrame[Schema].coerce(pd.DataFrame({"a": [1.0, 1.5], "b": [1.0, 2.0]}))

.. example-output

.. code-block:: text

   ValidationError: Column 'a': cannot coerce float64 to int without losing values

   Sample invalid values (showing first 1 of 1):
     Row 1: 1.5

* Numbers and bools are converted into each other (bools only from 0 and 1), Python
  objects (an ``object`` column) into the dtype of their type, and, with polars, dates and
  timezone-naive datetimes into each other (datetimes into dates only at midnight) and
  categoricals into ``str``. An annotated dtype such as ``pd.DatetimeTZDtype("ns", "UTC")``
  or ``pl.Datetime("us", "UTC")`` is converted to from another time zone, but a date or
  timezone-naive column is not, since that would assume a time zone.
* With pandas, a dtype written as a class, such as ``pd.Int64Dtype``, is converted to as its
  default instance (``pd.Int64Dtype()``), as ``make_empty()`` gives it; a column already in
  another instance of the class, such as ``pd.StringDtype("pyarrow")`` for ``pd.StringDtype``,
  is left as it is. A class that needs arguments, such as ``pd.DatetimeTZDtype``, is not
  converted to. A string dtype takes columns of Python strings, of categories of strings and
  of other string dtypes; other values are not turned into strings.
* Strings are not parsed into numbers or dates; such columns fail validation as before.
* ``Optional[...]`` columns keep their nulls. With pandas, ``Optional[int]`` becomes
  ``Int64`` and ``Optional[bool]`` becomes ``boolean``. A non-optional column holding nulls
  is not converted, so validation reports the nulls.
* A column holding only nulls (or no rows) has no values to lose, so it is rebuilt in the
  declared type whatever its dtype. This includes List and Struct columns and columns
  declared with a dtype such as ``pd.Int64Dtype`` or ``pl.Date``, and a ``Literal`` column
  is rebuilt in the type of its values. A union column of only nulls in a dtype none of its
  members has is rebuilt as ``object`` with pandas and ``Null`` with polars. A non-optional
  one still fails validation for its nulls.
* Columns that already have the schema's type, union columns holding values, List and
  Struct columns holding values, and the index are left as they are. The given DataFrame is not modified.
* A ``Literal`` column holding values of several types, such as ``Literal["a", 0]``, is left
  as it is too, like a union, since there is no single type to convert it to (see the
  example below).
* ``coerce`` takes ``strict=`` like the constructor.

A ``Literal`` of values of one type is converted to that type, but a column of floats is not
turned into ints for ``Literal["a", 0]``, so it fails validation as before:

.. example-raises: ValidationError

.. code-block:: python

   from typing import Literal

   class Code(Protocol):
       code: Literal["a", 0]

   DataFrame[Code].coerce(pd.DataFrame({"code": [0.0]}))

.. example-output

.. code-block:: text

   ValidationError: Column 'code': expected str | int, got float64

   Sample invalid values (showing first 1 of 1):
     Row 0: 0.0

``pavise.polars.DataFrame`` has the same method. ``LazyFrame`` has none; collect it
first, see :ref:`polars-lazyframe-coerce`.

Filling Nulls Before Coercing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``coerce`` never fills nulls, since that changes the data rather than its type. Schemas
have no counterpart of pandera's ``Field(default=...)``; fill the nulls with ``fillna``
before ``coerce`` instead:

.. code-block:: python

   class ActiveSchema(Protocol):
       is_active: bool
       score: int

   raw = pd.DataFrame({"is_active": [True, None], "score": [1.0, None]})
   active = DataFrame[ActiveSchema].coerce(raw.fillna({"is_active": False, "score": 0}))
   print(active.dtypes.to_dict())

.. example-output

.. code-block:: text

   {'is_active': dtype('bool'), 'score': dtype('int64')}

With polars, use ``fill_null``:

.. code-block:: python

   import polars as pl
   from pavise.polars import DataFrame as PolarsDataFrame

   raw = pl.DataFrame({"is_active": [True, None], "score": [1.0, None]})
   active = PolarsDataFrame[ActiveSchema].coerce(
       raw.with_columns(pl.col("is_active").fill_null(False), pl.col("score").fill_null(0))
   )
   print(dict(active.schema))

.. example-output

.. code-block:: text

   {'is_active': Boolean, 'score': Int64}

Creating Empty DataFrames
--------------------------

You can create an empty DataFrame that conforms to your schema using the ``make_empty()`` class method.
This is useful for initializing DataFrames, creating templates, or testing.

A column declared with a dtype class that needs arguments to be created, such as
``pd.DatetimeTZDtype``, ``pd.ArrowDtype``, ``pd.PeriodDtype``, ``pl.Enum`` or ``pl.List``,
accepts any such dtype in validation, but ``make_empty()`` cannot pick one and raises
``ValidationError`` naming the column. Declare it with an instance, such as
``pd.DatetimeTZDtype("ns", "UTC")``, to create empty DataFrames of the schema.

pandas Backend
~~~~~~~~~~~~~~

.. code-block:: python

   from typing import Protocol
   from pavise.pandas import DataFrame

   class UserSchema(Protocol):
       user_id: int
       name: str
       age: int | None

   # Create an empty DataFrame with the correct schema
   empty_df = DataFrame[UserSchema].make_empty()

   # Result: Empty DataFrame with columns [user_id, name, age]
   # - len(empty_df) == 0
   # - Columns have dtypes (int64, object, Int64)

For plain ``int | None`` and ``Optional[int]`` columns, ``make_empty()`` uses
the nullable pandas ``Int64`` dtype so the column can hold missing values. A plain
``int`` column uses ``int64``. Explicit dtypes and width markers take precedence.

polars Backend
~~~~~~~~~~~~~~

.. code-block:: python

   from typing import Protocol
   from pavise.polars import DataFrame

   class UserSchema(Protocol):
       user_id: int
       name: str
       age: int

   # Create an empty DataFrame with the correct schema
   empty_df = DataFrame[UserSchema].make_empty()

   # Result: Empty DataFrame with columns [user_id, name, age]
   # - len(empty_df) == 0
   # - Columns have correct dtypes (Int64, Utf8, Int64)

Supported Features
~~~~~~~~~~~~~~~~~~

The ``make_empty()`` method supports all schema features:

* Basic types (int, float, str, bool)
* Datetime types (datetime, date, timedelta)
* Optional types (``Optional[T]``)
* NotRequired columns (``NotRequiredColumn[T]`` - included as empty columns)
* Literal types (uses base type)
* Annotated types with validators (uses base type, validators not applied)
* Backend-specific types (pandas ExtensionDtype, polars DataType)

Pickling
--------

A validated ``DataFrame[Schema]`` can be pickled, so it can be returned from a
``multiprocessing`` worker or stored in a pickle cache. It loads as
``DataFrame[Schema]`` again, for both the pandas and the polars backend.

.. example-skip

.. code-block:: python

   import pickle
   from typing import Protocol

   import pandas as pd
   from pavise.pandas import DataFrame

   class UserSchema(Protocol):
       user_id: int

   validated = DataFrame[UserSchema](pd.DataFrame({"user_id": [1, 2]}))
   loaded = pickle.loads(pickle.dumps(validated))
   assert isinstance(loaded, DataFrame[UserSchema])

The schema is pickled by reference, like any other class, so it must be importable
where the DataFrame is loaded. A schema defined inside a function cannot be pickled,
and ``pickle.dumps`` raises an error for it.

Loading does not validate the data again. If the schema may have changed since the
data was pickled, for example when reading an old cache, validate it again:

.. example-skip

.. code-block:: python

   revalidated = DataFrame[UserSchema](loaded)

A polars ``LazyFrame[Schema]`` can be pickled in the same way and loads as
``LazyFrame[Schema]`` again.
