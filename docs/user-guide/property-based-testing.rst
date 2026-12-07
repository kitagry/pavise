Property-Based Testing
======================

A schema says which DataFrames a function accepts. With `hypothesis <https://hypothesis.readthedocs.io/>`_,
pavise can turn that schema into a strategy that generates such DataFrames, so a test can try
your function on many inputs instead of a few hand-written ones.

Installation
------------

Strategies need the ``hypothesis`` extra, which installs hypothesis and numpy:

.. code-block:: bash

   pip install "pavise[pandas,hypothesis]"   # or "pavise[polars,hypothesis]"

Basic Usage
-----------

Import ``dataframes`` from the module of your backend, ``pavise.strategies.pandas`` or
``pavise.strategies.polars``, and pass it the schema:

.. code-block:: python

   from typing import Annotated, Literal, Protocol

   from hypothesis import given

   from pavise.pandas import DataFrame
   from pavise.strategies.pandas import dataframes
   from pavise.validators import Range, Unique


   class UserSchema(Protocol):
       user_id: Annotated[int, Unique()]
       name: str
       age: Annotated[int | None, Range(0, 150)]
       plan: Literal["free", "pro"]


   def count_pro_users(df: DataFrame[UserSchema]) -> int:
       return int((df["plan"] == "pro").sum())


   @given(dataframes(UserSchema))
   def test_count_pro_users(df: DataFrame[UserSchema]) -> None:
       assert 0 <= count_pro_users(df) <= len(df)

Each drawn DataFrame is a validated ``DataFrame[UserSchema]``, so it can be passed to typed
functions as is. The values follow the schema:

- every column has its declared type, with pandas' or polars' default dtype for it
- ``Optional`` columns get nulls: in none, some, half or all of the rows
- ``Literal`` and ``In`` values are picked from the allowed values
- ``Range``, ``Ge``, ``Gt``, ``Le`` and ``Lt`` bound numbers, datetimes, dates and timedeltas
- ``MinLen`` and ``MaxLen`` bound the length of strings
- ``Unique`` columns have no duplicates

Values are not only typical ones. Bounds, zero, empty and longest strings, infinities and
non-ASCII characters show up too, since they are where bugs tend to hide.

Number of Rows
--------------

A DataFrame has 0 to 1,000 rows by default. Change that with ``min_rows`` and ``max_rows``:

.. code-block:: python

   @given(dataframes(UserSchema, min_rows=1, max_rows=10_000))
   def test_count_pro_users_on_large_data(df: DataFrame[UserSchema]) -> None:
       assert count_pro_users(df) <= len(df)

A ``Unique`` column can hold only as many rows as it has distinct values. ``max_rows`` is then
lowered to that number, and a ``min_rows`` above it is rejected:

.. code-block:: python

   class SeatSchema(Protocol):
       seat: Annotated[int, Unique(), Range(1, 50)]

   dataframes(SeatSchema, max_rows=1_000)  # DataFrames of at most 50 rows

.. example-raises: InvalidArgument

.. code-block:: python

   dataframes(SeatSchema, min_rows=100)

.. example-output

.. code-block:: text

   InvalidArgument: column 'seat' is Unique but has only 50 distinct values, fewer than the 100 rows asked for

A polars DataFrame without columns has no rows, so for a schema without columns the polars
strategy only generates empty DataFrames.

Speed and Shrinking
-------------------

The columns are generated in bulk with numpy, rather than value by value as in
``hypothesis.extra.pandas``. A DataFrame of 10,000 rows and 10 columns takes 12 to 14 ms on an
Apple M3 Pro, validation included.

hypothesis only chooses the number of rows, a random seed and, for each column, the share of
nulls and whether to mix in edge values. When a test fails, hypothesis shrinks the failing
DataFrame to fewer rows, no nulls and no edge values. Fewer rows keep the first rows of a larger
DataFrame, so a failure caused by row 4 shrinks to a DataFrame of 5 rows. The values in those
rows are not simplified, though.

Failures are reproducible as with any hypothesis test: the example database replays them, and
``@seed`` and ``@reproduce_failure`` work.

Limitations
-----------

Some schemas cannot be generated yet. ``dataframes`` raises
``hypothesis.errors.InvalidArgument`` for them when it is called, before any test runs:

- ``Regex`` and ``Custom`` validators
- ``NotRequiredColumn`` columns and the pandas index (``__index__``)
- DataFrame-level checks: ``UniqueKeys``, ``Checked`` and ``@dataframe_check``
- list and struct columns, unions such as ``int | str``, ``Any``, and pandas or polars dtypes
  written as the column type
- validators that leave no value, such as ``Annotated[int, Range(5, 1)]``

.. example-raises: InvalidArgument

.. code-block:: python

   from pavise.validators import Regex


   class EmailSchema(Protocol):
       email: Annotated[str, Regex(r"[a-z]+@[a-z]+\.com")]


   dataframes(EmailSchema)

.. example-output

.. code-block:: text

   InvalidArgument: column 'email': Regex cannot be generated yet

Datetimes and dates are generated between the years 1700 and 2250, which pandas can hold in
nanoseconds, and timedeltas within about 100 years. NaN is never generated as a non-null value.

A ``Unique`` column asked to fill almost all of its distinct values is slow, as random values
keep repeating ones already drawn. For example, filling all 63,488 one-character strings of
``Annotated[str, Unique(), MaxLen(1)]`` takes tens of seconds. Keep ``max_rows`` well below
the number of distinct values of such a column.

On pandas, ``In`` currently rejects nulls in an ``Optional`` column
(`#133 <https://github.com/kitagry/pavise/issues/133>`_), so a schema with an
``Annotated[T | None, In([...])]`` column can generate DataFrames that fail validation until
that is fixed. Likewise, with pandas 3, ``In`` does not match ``date`` values in a ``date``
column (`#134 <https://github.com/kitagry/pavise/issues/134>`_), so
``Annotated[date, In([...])]`` cannot be generated for pandas until that is fixed.
