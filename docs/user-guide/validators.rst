Validators
==========

Pavise provides validators to enforce data quality constraints beyond type checking.
Validators are attached to column types using ``typing.Annotated``.

.. note::

   Like ``@dataframe_check`` and ``@unique``, column validators are not part of the type.
   They are only checked at runtime, by ``DataFrame[Schema](df)`` or by ``collect()`` on a
   polars ``LazyFrame``. Type checkers ignore the metadata of ``Annotated``, so a type
   checker accepts a ``DataFrame`` of a schema with ``age: Annotated[int, Range(0, 150)]``
   where a ``DataFrame`` of a schema with ``age: int`` (or with another validator) is
   expected, and the other way around. To make a constraint part of the type, write it as a
   ``Check`` and declare it with ``Checked`` (see :ref:`checks-in-the-type`).

Two validators are equal, and hash alike, when they are of the same class and each of their
values is of the same type (and, for numpy values, the same dtype) and equal: ``In([1])``
equals ``In([1])`` but not ``In([1.0])`` or ``In([True])``, and ``Ge(np.timedelta64(1, "D"))``
does not equal ``Ge(np.timedelta64(86_400, "s"))``. Comparing validators never raises. Python
caches ``Annotated`` types by equality, so this keeps each annotation's own validators.

.. note::

   In pavise 0.4.0 and earlier, validators compared their values with ``==`` alone, so
   ``In([1])`` equaled ``In([1.0])``, and one annotation could carry another's validator.
   Comparing validators whose numpy values numpy cannot compare, such as days with
   picoseconds, raised ``OverflowError`` when the schema was defined
   (`#185 <https://github.com/kitagry/pavise/issues/185>`_).

Available Validators
--------------------

Range
~~~~~

Validates that numeric or temporal values are within a specified range.

.. example-setup

   import pandas as pd

   df = pd.DataFrame({"age": [30], "score": [85.5]})

.. code-block:: python

   from typing import Annotated, Protocol
   from pavise.validators import Range
   from pavise.pandas import DataFrame

   class Schema(Protocol):
       age: Annotated[int, Range(0, 150)]
       score: Annotated[float, Range(0.0, 100.0)]

   validated_df = DataFrame[Schema](df)

Error message example:

.. code-block:: text

   ValidationError: Column 'age': values must be in range [0, 150]

   Sample invalid values (showing first 3 of 3):
     Row 1: 200
     Row 3: -5
     Row 5: 300

Ge / Gt / Le / Lt
~~~~~~~~~~~~~~~~~

Validate one-sided numeric or temporal bounds. Use these instead of ``Range(0, float("inf"))``.

- ``Ge(value)``: values must be greater than or equal to ``value``
- ``Gt(value)``: values must be strictly greater than ``value``
- ``Le(value)``: values must be less than or equal to ``value``
- ``Lt(value)``: values must be strictly less than ``value``

.. note::

   ``Range``, ``Ge``, ``Gt``, ``Le`` and ``Lt`` require a numeric (integer, float, Decimal) or
   temporal (date, datetime, timedelta) column. On pandas, pyarrow-backed temporal columns such
   as ``date32[pyarrow]`` and ``timestamp[us][pyarrow]`` count as temporal. Applying them to any other column, including
   ``bool`` and string columns, raises ``ValidationError``
   (for example ``Column 'name': Ge requires a numeric or temporal column, got object``) on both
   backends. A bound that cannot be compared with the column, such as ``Ge(0)`` on a datetime
   column, also raises ``ValidationError``, and so does a duration or an instant on a numeric
   column (``Le(timedelta(seconds=1))`` on a float column) and an instant on a duration
   column. numpy's ``datetime64`` and ``timedelta64`` bounds compare exactly with date,
   datetime and duration columns, as the ``datetime`` and ``timedelta`` they name, even when
   they are finer than the column's time unit. Both backends decide this the same way. In pavise
   0.4.0 and earlier they did not (`#176 <https://github.com/kitagry/pavise/issues/176>`_).

   A NaN, NaT, NA or ``None`` bound (``float("nan")``, ``Decimal("NaN")``,
   ``np.datetime64("NaT")``, ``pd.NaT``, ``pd.NA``, ...) compares with no value, so it bounds
   nothing and is almost certainly a mistake. Creating the validator raises ``ValueError``, for
   example ``ValueError: Ge bound nan bounds nothing: NaN, NaT, NA and None compare with no
   value``. In pavise
   0.4.0 and earlier such a bound was accepted, and the backends read it differently
   (`#175 <https://github.com/kitagry/pavise/issues/175>`_).

.. example-setup

   df = pd.DataFrame({"price": [9.5], "quantity": [2], "discount": [0.1], "percentage": [None]})

.. code-block:: python

   from typing import Annotated, Optional, Protocol
   from pavise.validators import Ge, Gt, Le, Lt
   from pavise.pandas import DataFrame

   class Schema(Protocol):
       price: Annotated[float, Ge(0)]
       quantity: Annotated[int, Gt(0)]
       discount: Annotated[float, Ge(0), Lt(1)]
       percentage: Annotated[Optional[float], Le(100)]

   validated_df = DataFrame[Schema](df)

Bounds can be ``int``, ``float``, ``Decimal``, ``date``, ``datetime``, ``time`` or ``timedelta``,
so timestamp and decimal columns type-check as well:

.. code-block:: python

   from datetime import date, datetime
   from decimal import Decimal
   from typing import Annotated, Any, Protocol
   from pavise.validators import Ge, Range

   class Schema(Protocol):
       created_at: Annotated[datetime, Ge(datetime(2020, 1, 1))]
       birthday: Annotated[date, Range(date(1900, 1, 1), date(2025, 12, 31))]
       rate: Annotated[Any, Range(Decimal("0"), Decimal("1"))]

As with ``Range``, null values in ``Optional`` columns are not checked.

On a float column, a numeric bound is rounded to the column's precision before it is compared,
whatever its type (``int``, ``float`` or ``Decimal``). On a single-precision column
(``pd.Float32Dtype``, a ``float`` column stored as numpy ``float32``, ``pl.Float32``),
``Le(0.1)`` accepts ``0.1`` as stored in single precision (``0.10000000149...``), and
``Lt(0.1)`` rejects it. A bound beyond the column's range rounds to infinity. Both backends
decide this the same way, whatever their version and however pandas stores the column.

.. note::

   In pavise 0.4.0 and earlier, the pandas backend left the precision to numpy, pyarrow and
   Python, so it depended on the numpy version, the storage and the bound's type. For example,
   on numpy < 2 an ``int`` bound, or a ``float`` bound beyond ``3.4e38``, was compared with a
   single-precision column unrounded, and so was a ``Decimal`` bound with any float column
   (`#163 <https://github.com/kitagry/pavise/issues/163>`_). The polars backend raised
   ``InvalidOperationError`` for an ``int`` bound beyond the 128-bit integers on a float
   column, reported one beyond the double range as a bound it cannot compare, and on
   polars < 2 misread one beyond the 64-bit integers
   (`#169 <https://github.com/kitagry/pavise/issues/169>`_).

Error message example:

.. code-block:: text

   ValidationError: Column 'price': values must be >= 0

   Sample invalid values (showing first 2 of 2):
     Row 1: -1.0
     Row 3: -20.0

Unique
~~~~~~

Validates that column values are unique (no duplicates).

.. code-block:: python

   from pavise.validators import Unique

   class Schema(Protocol):
       user_id: Annotated[int, Unique()]
       email: Annotated[str, Unique()]

Error message example:

.. code-block:: text

   ValidationError: Column 'user_id': contains duplicate values

   Sample invalid values (showing first 4 of 4):
     Row 1: 2
     Row 2: 5
     Row 3: 2
     Row 4: 5

To require a combination of columns to be unique, use the ``@unique`` class decorator
(see :doc:`dataframe-checks`).

In
~~

Validates that column values are within a set of allowed values.

.. code-block:: python

   from pavise.validators import In

   class Schema(Protocol):
       status: Annotated[str, In(["pending", "approved", "rejected"])]
       priority: Annotated[int, In([1, 2, 3, 4, 5])]

As with ``Range``, null values in ``Optional`` columns are not checked.

Error message example:

.. code-block:: text

   ValidationError: Column 'status': contains values not in allowed values

   Sample invalid values (showing first 3 of 3):
     Row 1: 'invalid'
     Row 3: 'bad'
     Row 4: 'nope'

On a datetime column (including a pandas ``date`` column, which is stored as
``datetime64``), a ``date`` among the allowed values matches midnight of that day, as a
``date`` bound does. Only dates and datetimes can match a datetime column: a string such as
``"2024-01-01"`` never does, and neither does a naive date or datetime on a column with a time
zone. Nor does a value finer than the column's time unit. Both backends decide this the same
way, whatever their version, and so do pyarrow-backed pandas columns (such as
``timestamp[us][pyarrow]``).

On a date column, a ``date`` matches that day, and so does a naive datetime at midnight
(``datetime``, ``pd.Timestamp`` or ``np.datetime64``). A datetime at any other time, a
datetime with a time zone, and a string never match. This holds on both backends and however
pandas stores the column: ``datetime64``, ``date32[pyarrow]``, ``timestamp[pyarrow]`` or an
object column, even when its values are not at midnight (pavise accepts such values in a
``date`` column on pandas; they then match no allowed value). A union with ``date``, such as
``date | str``, reads datetimes the same way, unless it also has ``datetime`` or ``Any``.

.. code-block:: python

   from datetime import date
   from typing import Annotated, Protocol

   import pandas as pd

   from pavise.pandas import DataFrame
   from pavise.validators import In

   class Schema(Protocol):
       day: Annotated[date, In([date(2024, 1, 1), date(2024, 1, 2)])]

   DataFrame[Schema](pd.DataFrame({"day": pd.to_datetime(["2024-01-01", "2024-01-02"])}))

.. note::

   In pavise 0.3.3 and earlier, the pandas backend left this to ``Series.isin``: with pandas 2
   a string or a ``date`` matched a datetime64 column (with a ``FutureWarning``), and with
   pandas 3 neither did. The polars backend matched no ``date`` on a datetime column.
   pyarrow-backed pandas columns cast the allowed values to the column's type, so a string
   matched, an integer matched a timestamp column, and a datetime matched a date column
   whatever its time. pyarrow raised ``ArrowTypeError`` for an integer on a date column and
   for a naive value or a string on a column with a time zone. On an object column of dates
   and on a polars ``Date`` column, no datetime matched, even at midnight. To keep matching a
   string, pass the ``date`` or ``datetime`` it stands for instead.

   In pavise 0.4.0 and earlier, on a pandas ``date`` column holding values that are not at
   midnight, a datetime at another time (or with a time zone) still matched the values at
   that same time (`#167 <https://github.com/kitagry/pavise/issues/167>`_).

On a timedelta column, a ``np.timedelta64`` matches the durations of the same length, whatever
its unit: ``np.timedelta64(1, "D")`` matches ``timedelta(days=1)``. ``NaT``, durations in
months or years, which have no fixed length, and durations finer than the column's time unit
match nothing. Both backends decide this the same way, whatever their version, and so do
pyarrow-backed pandas columns (such as ``duration[us][pyarrow]``).

.. note::

   In pavise 0.4.0 and earlier, the polars backend raised an error for a ``np.timedelta64``
   among the allowed values of a ``Duration`` column, for some units or, with polars 1.0, for
   all of them, and polars 1.0 matched no value of a column in another time unit
   (`#184 <https://github.com/kitagry/pavise/issues/184>`_). On pandas, ``isin`` rounded a
   duration finer than the column's unit to that unit, raised an error for a
   ``np.timedelta64`` finer than nanoseconds (and, with pandas 3, in months) among other
   allowed values, and pyarrow-backed columns raised an error for any ``np.timedelta64``
   (`#186 <https://github.com/kitagry/pavise/issues/186>`_).

Regex
~~~~~

Validates that string values match a regular expression pattern.

The **whole string** must match the pattern (equivalent to Python's ``re.fullmatch``),
on both the pandas and polars backends, including pyarrow-backed pandas string columns.
``^`` and ``$`` anchors are therefore optional: ``Regex(r'[a-z]+')`` rejects ``'abc123'``.

The regex syntax follows the engine that runs it: Python's ``re`` for object and
``string[python]`` columns, RE2 for pyarrow-backed pandas columns, and the Rust ``regex``
crate for polars. Lookarounds and backreferences are not part of RE2 or the Rust ``regex``
crate, and verbose mode (``(?x)``) is not available on RE2.

On pyarrow-backed pandas columns, the pattern is also checked with Python's ``re`` before RE2
runs it, and which syntax is accepted also depends on the pandas version: pandas 3 falls back
to Python's ``re`` for some syntax RE2 lacks (such as lookbehind). Stick to syntax that both
engines support for portable schemas.

If the engine cannot compile the pattern (a syntax error, or syntax it does not support),
validation raises ``ValidationError`` naming the column and the pattern, for example
``Column 'v': invalid regex pattern '(': ...``.

.. note::

   In pavise 0.1.7 and earlier, the pandas backend only required the pattern to match at the
   start of the string (``re.match``), so ``Regex(r'[a-z]+')`` accepted ``'abc123'``.
   The polars backend anchored the pattern without grouping it, so a top-level alternation
   such as ``Regex(r'a|b')`` accepted ``'ab'``.
   If you relied on prefix matching, append ``.*`` to the pattern (e.g. ``Regex(r'[a-z]+.*')``).

.. code-block:: python

   from pavise.validators import Regex

   class Schema(Protocol):
       email: Annotated[str, Regex(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')]
       phone: Annotated[str, Regex(r'^\d{3}-\d{4}-\d{4}$')]

Error message example:

.. code-block:: text

   ValidationError: Column 'email': contains values that don't match the pattern

   Sample invalid values (showing first 2 of 2):
     Row 1: 'invalid'
     Row 3: 'bad@'

MinLen / MaxLen
~~~~~~~~~~~~~~~

Validates string length constraints. On a list column (``Annotated[list[int], MinLen(1)]``),
they check the number of elements instead (see :doc:`nested-types`).

.. code-block:: python

   from pavise.validators import MinLen, MaxLen

   class Schema(Protocol):
       username: Annotated[str, MinLen(3), MaxLen(20)]
       password: Annotated[str, MinLen(8)]

Error message example:

.. code-block:: text

   ValidationError: Column 'username': contains strings shorter than minimum length

   Sample invalid values (showing first 2 of 2):
     Row 0: 'ab' (length: 2)
     Row 2: 'x' (length: 1)

Custom
~~~~~~

Create custom validators for business-specific logic.

.. code-block:: python

   import datetime

   from pavise.validators import Custom

   def is_positive(value) -> bool:
       return value > 0

   def is_business_day(value) -> bool:
       return value.weekday() < 5

   class Schema(Protocol):
       amount: Annotated[int, Custom(is_positive, "must be positive")]
       date: Annotated[datetime.date, Custom(is_business_day, "must be a business day")]

Error message example:

.. code-block:: text

   ValidationError: Column 'amount': must be positive

   Sample invalid values (showing first 3 of 3):
     Row 1: -100
     Row 3: 0
     Row 7: -50

As with ``Range``, null values in ``Optional`` columns are not checked: the function is only
given the non-null values, so it does not need to handle ``None``, ``NaN`` or ``pd.NA``.
Each value is given as the Python value of the column's dtype, such as ``int`` for an
``Int64`` column whether or not it holds nulls, on every supported pandas and polars version.

Up to pavise 0.3.3, the pandas backend also called the function on nulls (unlike polars),
and pandas 2 gave it the values of an ``Int64`` column with nulls as floats. A function that
rejected nulls therefore made an ``Optional`` column fail with pandas; it no longer does.
Nulls in a column that is not ``Optional`` still fail the null check. A column annotated
with a dtype, such as ``pd.Int64Dtype`` or ``pl.Int64``, allows nulls on both backends, so
its nulls are not given to the function either. The same goes for the pandas index: nulls in
an index that is not ``Optional`` fail the null check, and a ``Custom`` function on an
``Optional`` index is not given them.

Combining Multiple Validators
------------------------------

You can attach multiple validators to a single column:

.. code-block:: python

   from typing import Annotated, Protocol
   from pavise.validators import Range, Custom

   def is_even(value) -> bool:
       return value % 2 == 0

   class Schema(Protocol):
       score: Annotated[int, Range(0, 100), Custom(is_even, "must be even")]

All validators are checked in order, and the first failure is reported.

Performance Considerations
--------------------------

Validators are only executed during runtime validation:

.. example-setup

   raw_df = pd.DataFrame({"score": [42]})

.. code-block:: python

   # No validation, no performance cost
   def process(df: DataFrame[Schema]) -> DataFrame[Schema]:
       return df

   # Validation happens here
   validated_df = DataFrame[Schema](raw_df)

   # No further validation cost
   result = process(validated_df)

For large DataFrames, consider validating only at system boundaries and relying on type checking for internal functions.
