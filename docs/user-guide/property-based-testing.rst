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

- every column has its declared type, with pandas' or polars' default dtype for it, or the
  dtype it is annotated with (see `The Index and Dtypes`_)
- ``Optional`` columns get nulls: in none, some, half or all of the rows
- ``Literal`` and ``In`` values are picked from the allowed values
- ``Range``, ``Ge``, ``Gt``, ``Le`` and ``Lt`` bound numbers, datetimes, dates and timedeltas
- ``MinLen`` and ``MaxLen`` bound the length of strings
- ``Regex`` strings match the pattern (see `Values from a Strategy`_)
- ``Custom`` functions accept every value: rows they reject are generated again
- ``Unique`` columns have no duplicates
- ``NotRequiredColumn`` columns are sometimes left out
- DataFrame-level constraints hold (see `Constraints across Columns`_)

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

Values from a Strategy
----------------------

Generated strings are random characters, which say little about what an email address or a
product code looks like. ``overrides`` gives a column the values of a hypothesis strategy
instead:

.. code-block:: python

   from hypothesis import strategies as st


   class ContactSchema(Protocol):
       email: str
       age: Annotated[int | None, Range(0, 150)]


   @given(dataframes(ContactSchema, overrides={"email": st.emails(), "age": st.integers(18, 65)}))
   def test_contacts(df: DataFrame[ContactSchema]) -> None:
       assert df["email"].str.contains("@").all()

hypothesis draws a pool of 1 to 32 values from the strategy for each DataFrame, and every row
picks one of them. The pool shrinks along with the rest of the example, towards the simplest
values of the strategy.

- The column keeps its validators: values they reject are left out of the pool. When they
  reject 20 distinct values drawn for one DataFrame and no value has passed before, an
  ``InvalidArgument`` names the column and its validators. A strategy with fewer distinct values, all rejected,
  ends in hypothesis' ``filter_too_much`` health check instead.
- A value of the wrong type for the column, such as ``1.5`` for an ``int`` column, raises
  ``InvalidArgument`` when it is drawn.
- ``Optional`` columns still get nulls, at the same rates as other columns.
- Columns of types the generator does not make take their values from ``overrides`` only (see
  `Types Given through Overrides`_).

A ``Regex`` column takes its values the same way, from
``hypothesis.strategies.from_regex(pattern, fullmatch=True)``, unless it is overridden.

A ``Unique`` column with values from a strategy draws a distinct value for each row, which
hypothesis can do for a few hundred values at most. Such a column holds 100 rows at most:
``max_rows`` is lowered to 100, and a ``min_rows`` above it is rejected. A strategy with fewer
distinct values than rows, such as ``st.sampled_from(["a", "b", "c"])``, gives a DataFrame of
as many rows as the distinct values it gave. With a ``min_rows`` close to 100, even the simplest
example draws many values, and hypothesis may fail its ``large_base_example`` health check;
suppress it in the test's ``settings`` if so.

.. code-block:: python

   from pavise.validators import Regex


   class ProductSchema(Protocol):
       code: Annotated[str, Regex(r"[A-Z]{3}-\d{4}"), Unique()]


   dataframes(ProductSchema, max_rows=1_000)  # DataFrames of at most 100 rows

Constraints across Columns
--------------------------

Unique keys (``UniqueKeys`` and ``@unique``) and DataFrame checks (``Checked`` and
``@dataframe_check``) are met by generating the rows that break them again:

.. code-block:: python

   from pavise.checks import Key, UniqueKeys, dataframe_check


   @dataframe_check(lambda df: df["start"] + df["hours"] <= 24, name="ends_by_midnight")
   class BookingSchema(UniqueKeys[Key[Literal["room", "start"]]], Protocol):
       room: Annotated[int, Range(1, 20)]
       start: Annotated[int, Range(0, 23)]
       hours: Annotated[int, Range(1, 4)]


   dataframes(BookingSchema)  # DataFrames of at most 480 rows: 20 rooms by 24 hours

- A row whose key repeats an earlier row's gets new values in its key columns. Nulls count as
  equal, as when pavise validates. A key holds as many rows as it has distinct combinations, so
  ``max_rows`` is lowered to that number, and a ``min_rows`` above it is rejected. A key of
  one column works as ``Unique()`` on that column. Two keys sharing a column, such as
  ``Key[Literal["a", "b"]] | Key[Literal["b", "c"]]``, may fail to fill nearly all of the
  second key's combinations.
- A check returning a boolean Series (or, with polars, an expression) gets new values for every
  column of the rows it rejects, except ``Unique`` columns and the columns of a key with no
  more than 65,536 combinations, which would then repeat values. A key with a column in
  ``overrides`` or with a ``Regex`` holds 32 times as many rows as its other columns allow at
  most, and its rows are drawn again from the pool.
  A check that only looks at each row on its own still lets fewer rows keep the first rows of
  a larger DataFrame.
- A check returning one bool cannot tell which rows to change, so the whole DataFrame is
  generated again from another seed, 10 times at most.

When rows still break a key or a check after 200 attempts, or a check returning one bool
rejects 10 DataFrames in a row, ``InvalidArgument`` names the key or the check. A check that
random values rarely meet gets there: ``df["a"] == df["b"]`` for two ``int`` columns needs two
random integers to be equal. So does a check that depends on the columns it cannot change.
``overrides`` with values that meet it, or columns whose bounds already make most rows pass,
help there.

The Index and Dtypes
--------------------

With pandas, ``__index__`` is generated like a column and set as the index, with the name and
validators of its annotation. ``tuple[...]`` makes a MultiIndex with one level per type, and the
validators apply to every level, as when pavise validates:

.. code-block:: python

   from pavise.validators import Ge


   class SalesSchema(Protocol):
       __index__: Annotated[tuple[str, int], ("region", "user_id")]
       amount: Annotated[float, Ge(0)]

pavise validates the index against Python types only, so a ``Literal`` or a dtype written as the
index type is rejected. polars has no index, and pavise validates ``__index__`` as an ordinary
column there, so the polars strategy generates it as one.

A column annotated with a dtype gets values of the matching Python type, then that dtype:

.. list-table::
   :header-rows: 1

   * - Values
     - pandas
     - polars
   * - integers, within the dtype's range
     - ``Int8Dtype`` to ``Int64Dtype``, ``UInt8Dtype`` to ``UInt64Dtype``
     - ``Int8`` to ``Int64``, ``UInt8`` to ``UInt64``
   * - floats
     - ``Float32Dtype``, ``Float64Dtype``
     - ``Float32``, ``Float64``
   * - booleans
     - ``BooleanDtype``
     - ``Boolean``
   * - strings
     - ``StringDtype``
     - ``String``, ``Categorical``
   * - the categories
     - ``CategoricalDtype([...])``
     - ``Enum([...])``
   * - datetimes
     - ``DatetimeTZDtype(unit, tz)``
     - ``Datetime``
   * - dates and timedeltas
     - none
     - ``Date``, ``Duration``

A dtype can be written as the class (``pd.Int8Dtype``, ``pl.Datetime``) or as an instance
(``pd.StringDtype("pyarrow")``, ``pl.Datetime("ms", "UTC")``). Unsigned 64-bit integers are
generated up to 2\ :sup:`63` - 1. Other dtypes need ``overrides`` (see
`Types Given through Overrides`_). These are rejected:

- ``Unique`` or a unique key over a single-precision column (``Float32Dtype``, ``Float32``),
  whose distinct values can be equal once rounded
- ``Range``, ``Ge``, ``Gt``, ``Le``, ``Lt`` and ``In`` on a datetime column with a time zone
  (``overrides`` for such a column may give aware datetimes, or naive ones read as UTC)

Types Given through Overrides
-----------------------------

The generator does not make list and struct columns, unions such as ``int | str``, ``Any``, or
dtypes outside the table above (``pd.ArrowDtype``, ``pl.List``, ``pl.Decimal`` and others).
Such a column takes the values of its override as they are:

.. code-block:: python

   from dataclasses import dataclass

   from pavise.validators import MaxLen


   @dataclass
   class Size:
       width: int
       height: int


   class ItemSchema(Protocol):
       tags: Annotated[list[str], MaxLen(3)]
       size: Size | None
       code: int | str


   dataframes(
       ItemSchema,
       overrides={
           "tags": st.lists(st.text(max_size=5)),
           "size": st.builds(Size, st.integers(0, 9), st.integers(0, 9)),
           "code": st.one_of(st.integers(), st.text()),
       },
   )

- pavise checks each value as it checks the column, and values it rejects are left out of the
  pool. Values that cannot be put in the column at all, such as a dict for a list column, are
  left out too.
- A struct column takes dicts, or instances of a dataclass, which become dicts (also within
  lists).
- The column gets the dtype pavise expects: ``pd.ArrowDtype`` for list and struct columns with
  pandas, an object column for unions with pandas and polars (``pl.Object``), and the dtype
  itself for a dtype annotation.
- ``Unique`` and unique keys compare values as pandas and polars do: by content, so ``[1, 2]``
  twice is a duplicate, and ``1``, ``1.0`` and ``True`` are duplicates of each other.
- Types pavise does not validate in any column, such as ``Decimal``, and dtype classes that
  need arguments, such as ``pd.ArrowDtype``, are rejected even with an override.

Without an override, such a column is rejected when ``dataframes`` is called, and the error
points at ``overrides``.

Speed and Shrinking
-------------------

The columns are generated in bulk with numpy, rather than value by value as in
``hypothesis.extra.pandas``. A DataFrame of 10,000 rows and 10 columns takes 12 to 14 ms on an
Apple M3 Pro, validation included.

hypothesis only chooses the number of rows, a random seed and, for each column, the share of
nulls, whether to mix in edge values and, for a ``NotRequiredColumn``, whether to leave it
out. When a test fails, hypothesis shrinks the failing DataFrame to fewer rows, no nulls, no
edge values and every column present. Fewer rows keep the first rows of a larger
DataFrame, so a failure caused by row 4 shrinks to a DataFrame of 5 rows. The values in those
rows are not simplified, though.

Failures are reproducible as with any hypothesis test: the example database replays them, and
``@seed`` and ``@reproduce_failure`` work.

Limitations
-----------

Some schemas cannot be generated. ``dataframes`` raises ``hypothesis.errors.InvalidArgument``
for them when it is called, before any test runs:

- list and struct columns, unions such as ``int | str``, ``Any``, and dtypes that are not in
  the table of `The Index and Dtypes`_, without ``overrides``
- validators that leave no value, such as ``Annotated[int, Range(5, 1)]``

.. example-raises: InvalidArgument

.. code-block:: python

   class TagsSchema(Protocol):
       tags: list[str]


   dataframes(TagsSchema)

.. example-output

.. code-block:: text

   InvalidArgument: column 'tags': list[str] columns cannot be generated yet; pass overrides={'tags': ...} with a hypothesis strategy for its values

A ``Custom`` function that rejects nearly every generated value cannot be satisfied by
generating rows again. After 50 attempts, an ``InvalidArgument`` suggests an override with
values the function accepts.

Datetimes and dates are generated between the years 1700 and 2250, which pandas can hold in
nanoseconds, and timedeltas within about 100 years. NaN is never generated as a non-null value.

Datetimes and timedeltas are generated in microseconds, so some values allowed by ``In`` are
never generated, although the validators accept them: a ``np.datetime64`` or
``np.timedelta64`` finer than microseconds, such as
``np.datetime64("2024-01-01T00:00:00.000000001")``, ``NaT``, and a ``np.timedelta64`` in
months or years, which matches no duration. On a date column, as the validators read them,
only datetimes at midnight are generated, as their dates. A ``np.datetime64`` or
``np.timedelta64`` bound is rounded inwards to the generated unit, so a bound such as
``Ge(np.timedelta64(1500, "ns"))`` generates values from 2 microseconds.

A ``Unique`` column asked to fill almost all of its distinct values is slow, as random values
keep repeating ones already drawn. For example, filling all 63,488 one-character strings of
``Annotated[str, Unique(), MaxLen(1)]`` takes tens of seconds. Keep ``max_rows`` well below
the number of distinct values of such a column.
