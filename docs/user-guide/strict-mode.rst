Strict Mode
===========

By default, Pavise ignores extra columns not defined in the schema. This follows the philosophy of structural subtyping: a DataFrame with more columns can be used where fewer are expected.

However, in some cases you may want to reject DataFrames with unexpected columns. This is where strict mode comes in.

Enabling Strict Mode
--------------------

Pass ``strict=True`` to the DataFrame constructor:

.. example-setup

   import pandas as pd

   df = pd.DataFrame({"user_id": [1], "name": ["Alice"]})

.. code-block:: python

   from typing import Protocol
   from pavise.pandas import DataFrame

   class UserSchema(Protocol):
       user_id: int
       name: str

   # This will fail if df has columns other than user_id and name
   validated_df = DataFrame[UserSchema](df, strict=True)

Error Message
-------------

If the DataFrame contains extra columns, you'll get a clear error:

.. code-block:: text

   ValidationError: Strict mode: unexpected columns ['address', 'age', 'email']

Strict mode also rejects struct fields that the struct schema does not define (see
:doc:`nested-types`):

.. code-block:: text

   ValidationError: Column 'address': Strict mode: unexpected struct fields ['country']

Keeping Only the Schema's Columns
---------------------------------

Pavise does not drop columns, since that loses data. To keep only the schema's columns, select
them before validating, with the names ``pavise.columns(schema)`` gives. It reads the schema
as validation does: inherited columns first, read-only ``property`` columns and
``NotRequiredColumn`` columns included, ``ClassVar`` members and the pandas index
(``__index__``) left out. polars has no index and validates ``__index__`` as a column, so a
polars schema that declares it must add the name back.

.. code-block:: python

   import pandas as pd
   import polars as pl
   import polars.selectors as cs
   from typing import ClassVar, Protocol

   import pavise
   from pavise.pandas import DataFrame as PandasDataFrame
   from pavise.polars import DataFrame as PolarsDataFrame

   class UserSchema(Protocol):
       user_id: int
       name: str
       VERSION: ClassVar[int] = 1

   print(pavise.columns(UserSchema))  # ('user_id', 'name')

   raw = {"debug": [True], "name": ["Alice"], "user_id": [1]}

   # pandas
   users = PandasDataFrame[UserSchema](pd.DataFrame(raw)[list(pavise.columns(UserSchema))])

   # polars (DataFrame and LazyFrame)
   users_pl = PolarsDataFrame[UserSchema](
       pl.DataFrame(raw).select(cs.by_name(*pavise.columns(UserSchema)))
   )

Both give the columns in the schema's order. With polars, select the columns with
``polars.selectors.by_name`` rather than ``pl.col`` or plain strings in ``select``, which
read a name like ``"^a$"`` as a regular expression and ``"*"`` as every column.
``by_name`` itself reads ``"^...$"`` names as regular expressions before polars 1.38; on an
older polars, a ``DataFrame`` takes such names as they are with
``df[list(pavise.columns(Schema))]``.

A ``NotRequiredColumn`` column may be missing, and selecting a missing name fails on both
backends. Leave such names out first, as in
``[c for c in pavise.columns(Schema) if c in present]`` with ``present = set(df.columns)``
(``lf.collect_schema().names()`` for a ``LazyFrame``, whose ``columns`` warns that it resolves
the schema). ``by_name(..., require_all=False)`` does the same, but keeps the frame's order
instead of the schema's before polars 1.32.

Use Cases
---------

Strict mode is useful when:

1. **Enforcing exact schemas**: You want to ensure the DataFrame has exactly the columns you expect
2. **Detecting typos**: Extra columns might indicate typos in column names
3. **API contracts**: You're receiving data from an external source and want to enforce a strict contract

Example: API Data Validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. example-setup

   def fetch_from_api():
       return {"id": [1], "timestamp": pd.to_datetime(["2024-01-01"]), "value": [1.0]}

.. code-block:: python

   import datetime
   from typing import Protocol
   from pavise.pandas import DataFrame
   import pandas as pd

   class APIResponseSchema(Protocol):
       id: int
       timestamp: datetime.datetime
       value: float

   # Validate API response strictly
   response_data = fetch_from_api()
   df = pd.DataFrame(response_data)

   # Fail if API returns unexpected columns
   validated_df = DataFrame[APIResponseSchema](df, strict=True)

When Not to Use Strict Mode
----------------------------

Avoid strict mode when:

1. **Internal processing**: For internal functions, extra columns are usually harmless
2. **Data pipelines**: Intermediate steps may add temporary columns
3. **Flexibility needed**: You want to allow DataFrames to have additional context

Example: Flexible Processing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. example-setup

   df = pd.DataFrame({"user_id": [1], "name": ["Alice"], "age": [30], "email": ["alice@example.com"]})

.. code-block:: python

   class MinimalSchema(Protocol):
       user_id: int
       name: str

   # Allow extra columns for flexibility
   def process_users(df: DataFrame[MinimalSchema]) -> DataFrame[MinimalSchema]:
       # df might have age, email, etc. - that's OK
       # We only care about user_id and name
       return df

   # Don't use strict=True here
   validated_df = DataFrame[MinimalSchema](df)  # Extra columns are ignored
   result = process_users(validated_df)

Combining with Validators
--------------------------

Strict mode works with validators:

.. example-setup

   df = pd.DataFrame({"age": [30], "score": [85.5]})

.. code-block:: python

   from typing import Annotated
   from pavise.validators import Range

   class StrictSchema(Protocol):
       age: Annotated[int, Range(0, 150)]
       score: Annotated[float, Range(0.0, 100.0)]

   # Both type validation, validators, and column strictness are enforced
   validated_df = DataFrame[StrictSchema](df, strict=True)
