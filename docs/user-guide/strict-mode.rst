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

Pass ``strict="filter"`` to drop the columns the schema does not have instead of rejecting
them. The result holds the schema's columns in the schema's order (inherited columns first),
whatever their order in the input, and the input is not modified:

.. code-block:: python

   import pandas as pd
   from typing import Protocol
   from pavise.pandas import DataFrame

   class UserSchema(Protocol):
       user_id: int
       name: str

   raw = pd.DataFrame({"debug": [True], "name": ["Alice"], "user_id": [1]})
   users = DataFrame[UserSchema](raw, strict="filter")
   print(list(users.columns))  # ['user_id', 'name']

``strict="filter"`` works the same with ``DataFrame[Schema].coerce``, which drops the columns
before converting, and with ``pavise.polars.DataFrame``. A polars ``LazyFrame[Schema]`` adds the
selection to its query without collecting it. Columns are taken by name, so a polars column
named like a pattern (``"^a$"`` or ``"*"``) is taken as it is. A ``NotRequiredColumn`` column
is kept when it is there, the pandas index is left as it is, and the fields of a struct column
are not filtered. Missing columns and the other checks fail as usual.

Column Names of a Schema
~~~~~~~~~~~~~~~~~~~~~~~~

``pavise.columns(schema)`` gives the names of the schema's columns as validation reads them,
in the order ``strict="filter"`` returns them: read-only ``property`` columns and
``NotRequiredColumn`` columns are included, ``ClassVar`` members and the pandas index
(``__index__``) are not:

.. code-block:: python

   from typing import ClassVar
   from pavise import columns

   class VersionedUser(UserSchema, Protocol):
       VERSION: ClassVar[int] = 1

       @property
       def age(self) -> int: ...

   print(columns(VersionedUser))  # ('user_id', 'name', 'age')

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
