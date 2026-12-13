# pyright: reportUnnecessaryTypeIgnoreComment=true
"""Type checking cases for fail_fast and ValidationErrorGroup, verified by pyright and never run."""

from typing import Protocol, assert_type

import pandas as pd
import polars as pl

from pavise import pandas as pv_pd
from pavise import polars as pv_pl
from pavise.exceptions import FailureCase, ValidationError, ValidationErrorGroup


class User(Protocol):
    id: int


assert_type(pv_pd.DataFrame[User](pd.DataFrame(), fail_fast=False), pv_pd.DataFrame[User])
assert_type(pv_pd.DataFrame[User].coerce(pd.DataFrame(), fail_fast=False), pv_pd.DataFrame[User])
assert_type(pv_pl.DataFrame[User](pl.DataFrame(), fail_fast=False), pv_pl.DataFrame[User])
assert_type(pv_pl.DataFrame[User].coerce(pl.DataFrame(), fail_fast=False), pv_pl.DataFrame[User])
assert_type(pv_pl.LazyFrame[User](pl.LazyFrame(), fail_fast=False).collect(), pv_pl.DataFrame[User])

try:
    pv_pd.DataFrame[User](pd.DataFrame(), fail_fast=False)
except ValidationErrorGroup as group:
    assert_type(group.exceptions, tuple[ValidationError, ...])
    assert_type(group.failure_cases, list[FailureCase])
