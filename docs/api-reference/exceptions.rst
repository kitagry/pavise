pavise.exceptions
=================

PaviseError
-----------

Base class for all exceptions raised by Pavise. ``PatrolError`` is kept as an
alias for backward compatibility.

.. autoclass:: pavise.exceptions.PaviseError
   :show-inheritance:

ValidationError
---------------

The main exception raised by Pavise when DataFrame validation fails.

.. autoclass:: pavise.exceptions.ValidationError
   :members:
   :show-inheritance:
   :special-members: __init__

Usage
~~~~~

.. example-setup

   from typing import Protocol

   import pandas as pd

   class Schema(Protocol):
       age: int

   raw_df = pd.DataFrame({"age": ["invalid"]})

.. code-block:: python

   from pavise.pandas import DataFrame
   from pavise.exceptions import ValidationError

   try:
       validated_df = DataFrame[Schema](raw_df)
   except ValidationError as e:
       print(f"Validation failed: {e}")
       print(f"Column: {e.column_name}")
       print(f"Invalid samples: {e.invalid_samples}")

ValidationErrorGroup
--------------------

Raised with every error when validation runs with ``fail_fast=False``. It is a
``ValidationError`` and an ``ExceptionGroup`` of the errors (see
:doc:`../user-guide/error-messages`).

.. autoclass:: pavise.exceptions.ValidationErrorGroup
   :members: exceptions
   :show-inheritance:

FailureCase
-----------

One failure in a form programs can read, as listed by ``failure_cases`` (see
:doc:`../user-guide/error-messages`).

.. autoclass:: pavise.exceptions.FailureCase
   :show-inheritance:

HIDDEN
------

Given in place of the values of a ``Sensitive`` column (see
:doc:`../user-guide/error-messages`).

.. autodata:: pavise.exceptions.HIDDEN
   :no-value:
