polars Backend
==============

The polars backend provides validation for polars DataFrames.

Installation
------------

.. code-block:: bash

   pip install pavise[polars]

Basic Usage
-----------

.. code-block:: python

   from typing import Protocol
   from pavise.polars import DataFrame
   import polars as pl

   class UserSchema(Protocol):
       user_id: int
       name: str
       age: int

   # Create a polars DataFrame
   df = pl.DataFrame({
       "user_id": [1, 2, 3],
       "name": ["Alice", "Bob", "Charlie"],
       "age": [25, 30, 35]
   })

   # Validate
   validated_df = DataFrame[UserSchema](df)

Type Mapping
------------

Pavise maps Python types to polars dtypes:

================  =====================
Python Type       polars dtype
================  =====================
``int``           Int64
``float``         Float64
``str``           Utf8
``bool``          Boolean
``datetime``      Datetime
``date``          Date
``timedelta``     Duration
``Optional[T]``   Nullable version of T
================  =====================

To require an integer width or whether a datetime has a time zone, see
:ref:`integer-widths-and-time-zones`.

polars DataType
---------------

You can use polars data types directly:

.. code-block:: python

   import polars as pl

   class Schema(Protocol):
       category: pl.Categorical
       value: pl.Int64
       text: pl.Utf8

   df = pl.DataFrame(
       {"category": ["a", "b"], "value": [1, 2], "text": ["x", "y"]},
       schema_overrides={"category": pl.Categorical},
   )
   validated_df = DataFrame[Schema](df)

This gives you precise control over the polars dtype. As for other columns, a column that may
hold nulls is declared ``Optional``: ``value: pl.Int64`` rejects ``[1, None]``, while
``value: Optional[pl.Int64]`` accepts it.

Parameterized dtypes such as ``pl.List(pl.Utf8)``, ``pl.Struct({...})`` or
``pl.Array(pl.Int64, 2)`` can be written as instances, which the column's dtype must equal.
For list and struct columns, ``list[X]`` and nested ``Protocol`` schemas are usually more
convenient (see :doc:`nested-types`).

Nullable Types
--------------

Unlike pandas, polars types are nullable by default:

.. code-block:: python

   from typing import Optional

   class Schema(Protocol):
       value: Optional[int]  # Allows null values

   df = pl.DataFrame({"value": [1, 2, None]})  # dtype: Int64 (nullable)
   validated_df = DataFrame[Schema](df)

For non-nullable columns, don't use Optional:

.. example-raises: ValidationError

.. code-block:: python

   class Schema(Protocol):
       value: int  # No nulls allowed

   df = pl.DataFrame({"value": [1, 2, None]})
   validated_df = DataFrame[Schema](df)  # Raises ValidationError

Performance Considerations
--------------------------

polars is designed for performance, and Pavise validation is fast on polars DataFrames.
However, the same principles apply:

1. Validate once at system boundaries
2. Use type annotations without validation for internal functions
3. Trust the type system after initial validation

.. example-setup

   raw_df = pl.DataFrame({"user_id": [1, 2], "name": ["Alice", "Bob"], "age": [25, 30]})

.. code-block:: python

   # Validate once
   validated_df = DataFrame[UserSchema](raw_df)

   # No validation overhead in internal functions
   def process(df: DataFrame[UserSchema]) -> DataFrame[UserSchema]:
       return df

   result = process(validated_df)

LazyFrame Support
-----------------

Pavise also supports polars LazyFrame for lazy evaluation workflows:

.. example-setup

   with open("users.csv", "w") as f:
       f.write("user_id,name\n1,Alice\n2,Bob\n")

.. code-block:: python

   from pavise.polars import LazyFrame, DataFrame

   class UserSchema(Protocol):
       user_id: int
       name: str

   # Wrap a LazyFrame with schema validation
   lf = pl.scan_csv("users.csv")
   validated_lf = LazyFrame[UserSchema](lf)

   # Schema is validated immediately (column existence and types)
   # Value-based validators are applied on collect()
   df: DataFrame[UserSchema] = validated_lf.collect()

LazyFrame Validation Behavior
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

LazyFrame validation happens in two stages:

1. **On construction**: Schema-level validation (column existence and types) using ``collect_schema()``
2. **On collect()**: Full validation including value-based validators (Range, Unique, etc.)

.. example-raises: ValidationError

.. code-block:: python

   from typing import Annotated
   from pavise.validators import Range

   class UserSchema(Protocol):
       user_id: int
       age: Annotated[int, Range(0, 150)]

   lf = pl.LazyFrame({"user_id": [1, 2], "age": [25, 200]})

   # Schema validation passes (types are correct)
   validated_lf = LazyFrame[UserSchema](lf)

   # Range validation fails on collect()
   df = validated_lf.collect()  # Raises ValidationError: age out of range

``LazyFrame[Schema](lf, fail_fast=False)`` raises every error of both stages instead of
the first one, as described in :ref:`collecting-every-error`.

Passing Options to collect()
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``collect()`` takes the same arguments as ``pl.LazyFrame.collect``, such as ``engine`` and
``optimizations``, and passes them to polars. The result is validated in the same way.

With ``background=True``, ``collect()`` returns an ``InProcessQuery`` instead of a DataFrame.
Its ``fetch_blocking()`` and ``fetch()`` validate the result and return ``DataFrame[Schema]``
(``fetch()`` returns ``None`` while the query is running), and ``cancel()`` cancels the query.

.. code-block:: python

   class Schema(Protocol):
       a: int

   lf = LazyFrame[Schema](pl.LazyFrame({"a": [1, 2]}))

   df = lf.collect(engine="streaming")

   query = lf.collect(background=True)
   df = query.fetch_blocking()  # Raises ValidationError if the result is invalid

Other Ways to Collect
~~~~~~~~~~~~~~~~~~~~~

``collect_async()`` and ``profile()`` validate the result in the same way as ``collect()``,
and take the same arguments as their polars counterparts.

- ``collect_async()`` returns an awaitable of ``DataFrame[Schema]``. The result is validated
  when it is awaited. With ``gevent=True``, it returns a ``GeventDataFrameResult`` whose
  ``get()`` validates the result.
- ``profile()`` returns ``(DataFrame[Schema], timings)``. Only the collected DataFrame is
  validated; the timings DataFrame is returned as polars made it. polars 2.0 removed
  ``LazyFrame.profile``, so this is only available with polars 1.x.

.. code-block:: python

   import asyncio

   async def main() -> DataFrame[Schema]:
       return await lf.collect_async()  # Raises ValidationError if the result is invalid

   df = asyncio.run(main())

.. example-skip

.. code-block:: python

   df, timings = lf.profile()  # polars 1.x only

To collect several LazyFrames at the same time, use ``pavise.polars.collect_all`` and
``collect_all_async`` instead of ``pl.collect_all`` and ``pl.collect_all_async``. They take
the same arguments as the polars functions, and validate the result of each
``LazyFrame[Schema]`` input and return it as ``DataFrame[Schema]``. Results of other
LazyFrames are returned as they are. With ``lazy=True``, the LazyFrame polars returns is
returned without validation. The return type is ``list[pl.DataFrame]``, since the inputs can
have different schemas, so a type checker sees each result as ``pl.DataFrame``.

``pl.collect_all`` and ``pl.collect_all_async`` themselves do not validate the results.

.. code-block:: python

   from pavise.polars import collect_all

   # At runtime, df is a DataFrame[Schema] and other is a pl.DataFrame
   df, other = collect_all([lf, pl.LazyFrame({"b": [1]})])

.. _polars-lazyframe-coerce:

Coercing LazyFrames
~~~~~~~~~~~~~~~~~~~

``LazyFrame`` has no ``coerce``. Collect it first and coerce the DataFrame:

.. code-block:: python

   class Schema(Protocol):
       a: int

   lf = pl.LazyFrame({"a": [1.0, 2.0]})
   df = DataFrame[Schema].coerce(lf.collect())

Creating Empty LazyFrames
~~~~~~~~~~~~~~~~~~~~~~~~~

Like DataFrame, LazyFrame supports ``make_empty()``:

.. code-block:: python

   empty_lf = LazyFrame[UserSchema].make_empty()
   # Returns LazyFrame with correct schema but no rows

Differences from pandas Backend
--------------------------------

1. **Nullable types**: polars types are nullable by default, pandas are not
2. **Type system**: polars has a richer type system (e.g., Categorical, Utf8)
3. **Performance**: polars validation is generally faster
4. **Index**: polars doesn't have an index concept, so ``__index__`` validation is not supported
5. **LazyFrame**: polars backend supports LazyFrame for lazy evaluation workflows

Method Chaining
---------------

polars preserves immutability, but type information is still lost:

.. example-setup

   class UserSchema(Protocol):
       user_id: int
       age: int

   class ResultSchema(Protocol):
       age: int
       user_id: float

   df = pl.DataFrame({"user_id": [1, 2, 3], "age": [25, 30, 30]})

.. code-block:: python

   validated_df = DataFrame[UserSchema](df)

   # Type information is lost after polars operations
   result = validated_df.group_by("age").mean()  # result is not DataFrame[UserSchema]

   # Re-validate if needed
   revalidated = DataFrame[ResultSchema](result)

The same holds for ``LazyFrame[Schema]``. Methods that build a new query, such as ``select``,
``filter`` and ``with_columns``, return a plain ``pl.LazyFrame``, so ``collect()`` does not validate
the result against the schema. ``clone()``, ``copy.copy()`` and ``copy.deepcopy()`` keep
``LazyFrame[Schema]``.

.. code-block:: python

   validated_lf = LazyFrame[UserSchema](df.lazy())

   # result_lf is a plain pl.LazyFrame
   result_lf = validated_lf.filter(pl.col("age") > 25)

   # Wrap it again to validate it on collect()
   revalidated_lf = LazyFrame[UserSchema](result_lf)
