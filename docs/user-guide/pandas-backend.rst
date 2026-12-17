pandas Backend
==============

The pandas backend provides validation for pandas DataFrames.

Installation
------------

.. code-block:: bash

   pip install pavise[pandas]

Basic Usage
-----------

.. code-block:: python

   from typing import Protocol
   from pavise.pandas import DataFrame
   import pandas as pd

   class UserSchema(Protocol):
       user_id: int
       name: str
       age: int

   # Create a pandas DataFrame
   df = pd.DataFrame({
       "user_id": [1, 2, 3],
       "name": ["Alice", "Bob", "Charlie"],
       "age": [25, 30, 35]
   })

   # Validate
   validated_df = DataFrame[UserSchema](df)

Type Mapping
------------

Pavise maps Python types to pandas dtypes:

================  =====================
Python Type       pandas dtype
================  =====================
``int``           int64
``float``         float64
``str``           object (str)
``bool``          bool
``datetime``      datetime64[ns]
``date``          object (``datetime.date``)
``timedelta``     timedelta64[ns]
``Optional[T]``   Nullable version of T
================  =====================

To require an integer width or whether a datetime has a time zone, see
:ref:`integer-widths-and-time-zones`.

pyarrow-backed temporal columns (``dtype_backend="pyarrow"``) are accepted as well:
``date`` accepts ``date32``/``date64`` and ``timestamp`` columns, ``datetime`` accepts
``timestamp`` columns, and ``timedelta`` accepts ``duration`` columns.

pandas has no date dtype of its own without pyarrow, so a ``date`` column holds
``datetime.date`` objects: ``make_empty()`` and the hypothesis strategies give it ``object``
dtype, and ``coerce`` leaves such a column as it is. The values compare with
``datetime.date``, which the values of a ``datetime64`` column (``pd.Timestamp``) do not.
Validation also accepts a ``datetime64`` column for ``date``, as above. A column that needs
the ``.dt`` accessor should be declared as ``datetime``, which is ``datetime64``:

.. code-block:: python

   from datetime import date, datetime

   class Event(Protocol):
       day: date           # objects of date
       starts_at: datetime  # datetime64[ns], with .dt

   events = DataFrame[Event].make_empty()
   events[events["day"] < date(2024, 1, 1)]  # compares with dates, even when empty

pandas ExtensionDtype
---------------------

You can use pandas extension dtypes directly:

.. code-block:: python

   from typing import Optional

   import pandas as pd

   class Schema(Protocol):
       category: pd.CategoricalDtype
       nullable_int: Optional[pd.Int64Dtype]
       string: pd.StringDtype

   df = pd.DataFrame({
       "category": pd.Categorical(["a", "b"]),
       "nullable_int": pd.array([1, None], dtype=pd.Int64Dtype()),
       "string": pd.array(["x", "y"], dtype=pd.StringDtype()),
   })
   validated_df = DataFrame[Schema](df)

This gives you more control over the exact dtype used. As for other columns, a column that may
hold nulls (``pd.NA``, ``NaT``, ...) is declared ``Optional``, whatever its dtype can hold:
``nullable_int: pd.Int64Dtype`` rejects ``[1, None]``.

Dtype instances such as ``pd.ArrowDtype(pa.list_(pa.string()))`` can be written as well, which
the column's dtype must equal. For list and struct columns, ``list[X]`` and nested ``Protocol``
schemas are usually more convenient (see :doc:`nested-types`).

Index Validation
----------------

Validate the index type using the special ``__index__`` attribute:

.. code-block:: python

   from typing import Protocol

   class Schema(Protocol):
       __index__: int  # Validates index is int64
       value: float

   # Create DataFrame with integer index
   df = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=[0, 1, 2])

   validated_df = DataFrame[Schema](df)

Named Index Validation
^^^^^^^^^^^^^^^^^^^^^^

Use ``Annotated`` to validate both the index type and name:

.. code-block:: python

   from typing import Protocol, Annotated

   class UserSchema(Protocol):
       __index__: Annotated[int, "user_id"]  # Validates type AND name
       username: str
       score: float

   # Create DataFrame with named index
   df = pd.DataFrame(
       {"username": ["alice", "bob"], "score": [95.0, 87.0]},
       index=pd.Index([1, 2], name="user_id")
   )

   validated_df = DataFrame[UserSchema](df)

   # This will fail - wrong index name
   df_wrong = pd.DataFrame(
       {"username": ["alice"], "score": [95.0]},
       index=pd.Index([1], name="id")  # Expected "user_id"
   )
   # ValidationError: Index: name expected 'user_id', got 'id'

MultiIndex Validation
^^^^^^^^^^^^^^^^^^^^^

For MultiIndex, use a tuple of types with a tuple of names:

.. code-block:: python

   from typing import Protocol, Annotated

   class RegionalSalesSchema(Protocol):
       __index__: Annotated[tuple[str, int], ("region", "user_id")]
       sales: float
       quantity: int

   # Create DataFrame with MultiIndex
   df = pd.DataFrame(
       {"sales": [100.0, 200.0, 150.0], "quantity": [5, 10, 7]},
       index=pd.MultiIndex.from_tuples(
           [("East", 1), ("East", 2), ("West", 1)],
           names=["region", "user_id"]
       )
   )

   validated_df = DataFrame[RegionalSalesSchema](df)

Nulls in the Index
^^^^^^^^^^^^^^^^^^

As with columns, an index that is not ``Optional`` must not contain nulls (``None``, ``NaN``,
``NaT`` or ``pd.NA``). Make the index type ``Optional`` to allow them. For a MultiIndex, make the
whole tuple ``Optional``; every level may then contain nulls.

.. example-raises: ValidationError

.. code-block:: python

   from typing import Optional

   class Schema(Protocol):
       __index__: float
       value: int

   class OptionalSchema(Protocol):
       __index__: Optional[float]
       value: int

   df = pd.DataFrame({"value": [1, 2]}, index=[0.5, float("nan")])
   DataFrame[OptionalSchema](df)  # OK
   DataFrame[Schema](df)  # ValidationError: Index: is non-optional but contains null values

The error names the level of a MultiIndex, such as
``Index level 0 ('region'): is non-optional but contains null values``.

Errors of the index have ``__index__`` as their ``column_name``, the name the schema gives the
index, and report rows by their index label, as for columns.

.. note::

   In pavise 0.3.3 and earlier, the pandas backend did not check the index for nulls, so a
   non-``Optional`` index with nulls passed validation.

Nullable Types
--------------

pandas converts integers with nulls to ``float64``, which does not match ``Optional[int]``.
Use the nullable ``Int64`` dtype instead:

.. example-raises: ValidationError

.. code-block:: python

   from typing import Optional

   class Schema(Protocol):
       value: Optional[int]

   df = pd.DataFrame({"value": [1, 2, None]}, dtype="Int64")
   validated_df = DataFrame[Schema](df)  # OK

   # pandas converts int to float64 when there are nulls
   df = pd.DataFrame({"value": [1, 2, None]})  # dtype: float64
   DataFrame[Schema](df)  # ValidationError

You can also use ``pd.Int64Dtype`` as the column type directly, ``Optional`` when the column
holds nulls:

.. code-block:: python

   class Schema(Protocol):
       value: Optional[pd.Int64Dtype]

   df = pd.DataFrame({"value": pd.array([1, 2, None], dtype=pd.Int64Dtype())})
   validated_df = DataFrame[Schema](df)

Method Chaining
---------------

Note: pandas method chaining may lose Pavise type information:

.. example-setup

   class UserSchema(Protocol):
       user_id: int
       name: str
       age: int

   class ResultSchema(Protocol):
       user_id: float

   df = pd.DataFrame({"user_id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 30]})
   raw_df = df

.. code-block:: python

   validated_df = DataFrame[UserSchema](df)

   # Type information is lost after pandas operations
   result = validated_df.groupby("age").mean(numeric_only=True)  # result is not DataFrame[UserSchema]

   # Re-validate if needed
   revalidated = DataFrame[ResultSchema](result)

Performance Considerations
--------------------------

Validation checks all rows for type correctness, which can be slow for large DataFrames.
For performance-critical code:

1. Validate once at system boundaries
2. Use type annotations without validation for internal functions
3. Trust the type system after initial validation

.. code-block:: python

   # Validate once
   validated_df = DataFrame[UserSchema](raw_df)

   # No validation overhead in internal functions
   def process(df: DataFrame[UserSchema]) -> DataFrame[UserSchema]:
       return df

   result = process(validated_df)
