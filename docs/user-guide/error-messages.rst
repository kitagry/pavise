Error Messages
==============

Pavise provides detailed error messages to help you quickly identify and fix validation issues.

Type Errors
-----------

When a column has the wrong type, Pavise shows:

* Expected type and actual type
* Sample invalid values (first 5 maximum)
* Row numbers for each invalid value

If the column's dtype is rejected but every value would pass on its own (for
example, an ``object`` column holding only ints for an ``int`` annotation), the
error has no sample section (see the second example below).

Example
~~~~~~~

.. code-block:: python

   from typing import Protocol
   from pavise.pandas import DataFrame
   from pavise.exceptions import ValidationError
   import pandas as pd

   class Schema(Protocol):
       age: int

   df = pd.DataFrame({"age": [25, "invalid", 30, 35, "bad", 40]})
   try:
       validated_df = DataFrame[Schema](df)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'age': expected int, got object

   Sample invalid values (showing first 2 of 2):
     Row 1: 'invalid'
     Row 4: 'bad'

When every value has the expected type but the dtype does not match, only the
first line is shown:

.. code-block:: python

   df = pd.DataFrame({"age": [25, 30, 35]}, dtype=object)
   try:
       validated_df = DataFrame[Schema](df)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'age': expected int, got object

Missing Columns
---------------

When a required column is missing:

.. code-block:: python

   class Schema(Protocol):
       user_id: int
       name: str

   df = pd.DataFrame({"user_id": [1, 2, 3]})  # Missing 'name'
   try:
       validated_df = DataFrame[Schema](df)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'name': missing

Validator Errors
----------------

Each validator provides detailed error messages.

Range Validator
~~~~~~~~~~~~~~~

.. code-block:: python

   from typing import Annotated
   from pavise.validators import Range

   class Schema(Protocol):
       age: Annotated[int, Range(0, 150)]

   df = pd.DataFrame({"age": [25, 200, 30, -5, 35, 300]})
   try:
       validated_df = DataFrame[Schema](df)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'age': values must be in range [0, 150]

   Sample invalid values (showing first 3 of 3):
     Row 1: 200
     Row 3: -5
     Row 5: 300

Comparison Validators (Ge / Gt / Le / Lt)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from typing import Annotated
   from pavise.validators import Ge

   class Schema(Protocol):
       price: Annotated[int, Ge(0)]

   df = pd.DataFrame({"price": [10, -1, 30, -20]})
   try:
       validated_df = DataFrame[Schema](df)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'price': values must be >= 0

   Sample invalid values (showing first 2 of 2):
     Row 1: -1
     Row 3: -20

``Gt``, ``Le`` and ``Lt`` report ``values must be > {value}``, ``<= {value}`` and ``< {value}`` respectively.

Unique Validator
~~~~~~~~~~~~~~~~

.. code-block:: python

   from pavise.validators import Unique

   class Schema(Protocol):
       user_id: Annotated[int, Unique()]

   df = pd.DataFrame({"user_id": [1, 2, 2, 3, 5, 5, 5]})
   try:
       validated_df = DataFrame[Schema](df)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'user_id': contains duplicate values

   Sample invalid values (showing first 5 of 5):
     Row 1: 2
     Row 2: 2
     Row 4: 5
     Row 5: 5
     Row 6: 5

Every row holding a duplicated value is reported, including the first occurrence.

In Validator
~~~~~~~~~~~~

.. code-block:: python

   from pavise.validators import In

   class Schema(Protocol):
       status: Annotated[str, In(["pending", "approved", "rejected"])]

   df = pd.DataFrame({"status": ["pending", "invalid", "approved", "bad"]})
   try:
       validated_df = DataFrame[Schema](df)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'status': contains values not in allowed values

   Sample invalid values (showing first 2 of 2):
     Row 1: 'invalid'
     Row 3: 'bad'

Regex Validator
~~~~~~~~~~~~~~~

.. code-block:: python

   from pavise.validators import Regex

   class Schema(Protocol):
       email: Annotated[str, Regex(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')]

   df = pd.DataFrame({"email": ["alice@example.com", "invalid", "bob@test.com", "bad@"]})
   try:
       validated_df = DataFrame[Schema](df)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'email': contains values that don't match the pattern

   Sample invalid values (showing first 2 of 2):
     Row 1: 'invalid'
     Row 3: 'bad@'

MinLen/MaxLen Validators
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from pavise.validators import MinLen

   class Schema(Protocol):
       username: Annotated[str, MinLen(3)]

   df = pd.DataFrame({"username": ["alice", "ab", "bob", "x"]})
   try:
       validated_df = DataFrame[Schema](df)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Column 'username': contains strings shorter than minimum length

   Sample invalid values (showing first 2 of 2):
     Row 1: 'ab' (length: 2)
     Row 3: 'x' (length: 1)

Strict Mode Errors
------------------

When strict mode is enabled and extra columns are present:

.. code-block:: python

   class Schema(Protocol):
       user_id: int
       name: str

   df = pd.DataFrame({
       "user_id": [1, 2, 3],
       "name": ["Alice", "Bob", "Charlie"],
       "age": [25, 30, 35],  # Extra column
       "email": ["a@test.com", "b@test.com", "c@test.com"]  # Extra column
   })

   try:
       validated_df = DataFrame[Schema](df, strict=True)
   except ValidationError as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   Strict mode: unexpected columns ['age', 'email']

.. _collecting-every-error:

Collecting Every Error
----------------------

Validation stops at the first error by default. Pass ``fail_fast=False`` to check
every column, validator and DataFrame-level check, and raise all the errors together
as a ``ValidationErrorGroup``:

.. code-block:: python

   from typing import Annotated, Protocol

   import pandas as pd

   from pavise.exceptions import ValidationError, ValidationErrorGroup
   from pavise.pandas import DataFrame
   from pavise.validators import Ge, Unique

   class User(Protocol):
       id: Annotated[int, Unique()]
       name: str
       age: Annotated[int, Ge(0)]

   df = pd.DataFrame({"id": [1, 1, 2], "name": ["a", "b", None], "age": [10, -1, 20]})

   try:
       DataFrame[User](df, fail_fast=False)
   except ValidationErrorGroup as e:
       print(e)

Output:

.. example-output

.. code-block:: text

   3 validation errors
     Column 'id': contains duplicate values
     Column 'name': is non-optional but contains null values
     Column 'age': values must be >= 0

Each error, with its sample invalid values, is in ``e.exceptions``, and the traceback
shows them one by one.

``ValidationErrorGroup`` is both a ``ValidationError``, so ``except ValidationError``
catches it as before, and an ``ExceptionGroup``, so ``except*`` works too. It is raised
even when only one error is found, so the type of the error does not depend on the data.

.. example-setup

   import pandas as pd
   from pavise.pandas import DataFrame

   raw = pd.DataFrame({"id": [1], "name": ["a"], "age": [-1]})

.. code-block:: python

   try:
       DataFrame[User](raw, fail_fast=False)
   except* ValidationError as group:
       for error in group.exceptions:
           print(error.column_name)

Some checks only make sense once others pass, so they are skipped after a failure:

* A column that is missing or of the wrong type (including nulls in a non-optional
  column) skips its validators. The validators of a column are otherwise run one by one.
* A unique key (``UniqueKeys`` or ``@unique``) is checked only if its columns passed the
  type check.
* ``@dataframe_check`` functions, which may read any column, run only if every column
  passed the type check.
* Inside a List or Struct column, each path (such as ``address.zip`` or ``tags[]``) is
  checked like a column: a path of the wrong type skips the values below it, and nulls or
  values outside a ``Literal`` skip the validators at that path. The validators of a List
  or Struct, such as a ``Custom`` on ``address``, run only if every path below it passed
  these checks, since they read the values below.

``fail_fast`` is accepted everywhere validation runs:

* ``DataFrame[Schema](df, fail_fast=False)`` on pandas and polars
* ``DataFrame[Schema].coerce(df, fail_fast=False)``, which also reports the columns that
  cannot be converted, once each
* ``LazyFrame[Schema](lf, fail_fast=False)``, which raises every column and dtype error
  when it is created, and keeps the setting for the values checked by ``collect()``,
  ``collect(background=True)``, ``collect_async()``, ``profile()`` and
  ``pavise.polars.collect_all`` / ``collect_all_async``. Those collect several LazyFrames
  at once and raise the errors of the first result that fails.

Failure Cases
-------------

The message shows a few sample rows for people to read. For programs, such as a log, an
alert or a data quality dashboard, every error also has ``failure_cases``: a list of
``FailureCase`` with the column, the check that failed, and every failing row and value.

.. code-block:: python

   from typing import Annotated, Protocol

   import pandas as pd

   from pavise.exceptions import ValidationError
   from pavise.pandas import DataFrame
   from pavise.validators import Ge

   class User(Protocol):
       name: str
       age: Annotated[int, Ge(0)]

   df = pd.DataFrame({"name": ["a", None, "c"], "age": [10, -1, -2]})

   try:
       DataFrame[User](df, fail_fast=False)
   except ValidationError as e:
       for case in e.failure_cases:
           print(case)

Output:

.. example-output

.. code-block:: text

   FailureCase(column='name', path=None, check='nullable', row=1, value=None)
   FailureCase(column='age', path=None, check='Ge(value=0)', row=1, value=-1)
   FailureCase(column='age', path=None, check='Ge(value=0)', row=2, value=-2)

Each ``FailureCase`` has:

* ``column``: the column that failed (``__index__`` for the index of a pandas DataFrame),
  or ``None`` for a check of the whole DataFrame
* ``path``: where inside a List or Struct column the failure is, such as ``tags[]``
* ``check``: the check that failed. A validator is named as written in the schema, such
  as ``Ge(value=0)`` (a ``Custom`` validator by its message: ``Custom('must be positive')``).
  The other checks are ``missing``, ``duplicate_column``, ``dtype``, ``nullable``,
  ``literal``, ``strict`` (the extra column is the ``value``), ``index_name``, ``coerce``,
  ``unique_key('user_id', 'date')``, ``dataframe_check('start_before_end')`` and ``schema``
  (the schema cannot be applied, such as an unsupported type)
* ``row``: the index label on pandas, the row number on polars
* ``value``: the value that failed. For a unique key, the key; for a
  ``@dataframe_check``, the row's schema columns as a dict

A failure of a whole column or DataFrame, such as a missing column, has one
``FailureCase`` whose ``row`` and ``value`` are ``None``.

Unlike the samples in the message, ``failure_cases`` holds every failing row. It is
built when it is first read, so the error keeps the data it was raised on until then.
To turn it into a DataFrame:

.. code-block:: python

   from dataclasses import asdict

   try:
       DataFrame[User](df, fail_fast=False)
   except ValidationError as e:
       report = pd.DataFrame([asdict(case) for case in e.failure_cases])

Hiding Sensitive Values
-----------------------

Errors are often sent on to logs, chat notifications or error trackers. To keep the values
of a column, such as e-mail addresses, out of them, mark the column with ``Sensitive()``:

.. code-block:: python

   from pavise.types import Sensitive
   from pavise.validators import Regex

   class Contact(Protocol):
       email: Annotated[str, Regex(r".+@.+"), Sensitive()]
       age: Annotated[int, Ge(0)]

   df = pd.DataFrame({"email": ["alice@example.com", "bob-at-example.com"], "age": [1, -1]})

   try:
       DataFrame[Contact](df, fail_fast=False)
   except ValidationError as e:
       for error in e.exceptions:
           print(error)
       for case in e.failure_cases:
           print(case)

Output:

.. example-output

.. code-block:: text

   Column 'email': contains values that don't match the pattern

   Sample invalid values (showing first 1 of 1):
     Row 1: <hidden>
   Column 'age': values must be >= 0

   Sample invalid values (showing first 1 of 1):
     Row 1: -1
   FailureCase(column='email', path=None, check="Regex(pattern='.+@.+')", row=1, value=<hidden>)
   FailureCase(column='age', path=None, check='Ge(value=0)', row=1, value=-1)

The column is validated as usual; only what errors show changes:

* Messages show the column's values as ``<hidden>``, and ``invalid_samples`` and
  ``failure_cases`` give ``pavise.exceptions.HIDDEN`` for them (not ``None``, which is a
  null value).
* The rows of a ``@dataframe_check`` and the keys of a unique check hide the value of the
  column and keep the others, e.g. ``{'email': <hidden>, 'age': 120}``.
* On the index of a pandas DataFrame (``__index__: Annotated[str, "user_id", Sensitive()]``),
  it hides the index's values and the row labels of every error, which would otherwise
  show them. Row numbers of polars are never hidden.
* The marker is part of the schema, so it applies to every way of validating:
  ``DataFrame[S](df)``, ``coerce``, ``LazyFrame`` and its ``collect`` methods, and
  ``fail_fast=False``.
* It can be put on a column, including a List or Struct column as a whole, but not on a
  field inside one.

Column names and checks, such as ``Ge(value=0)`` or the pattern of ``Regex``, are written
in the schema and are still shown. So is the message of a ``Custom`` validator, which may
not quote the values it checks. An exception that a ``Custom`` validator or a DataFrame
check raises itself, rather than returning False, is not a ``ValidationError`` and is
passed on as it is. ``Sensitive()`` controls what errors show, not what they refer to:
like any exception, an error keeps its traceback, whose frames refer to the DataFrame.

Performance Notes
-----------------

To avoid overwhelming output and maintain performance:

* Error messages show at most 5 sample invalid values, along with the total
  number of invalid values
* Duplicate detection counts each row holding a duplicated value, so the 5
  samples may come from fewer than 5 distinct values

For large DataFrames, consider sampling before validation during development.
