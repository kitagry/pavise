# pyright: reportUnnecessaryTypeIgnoreComment=true
"""Type checking cases for coerce, verified by pyright and never run."""

from typing import Protocol, assert_type

import pandas as pd
import polars as pl

from pavise import pandas as pv_pd
from pavise import polars as pv_pl


class User(Protocol):
    id: int


class UserFrame(pv_pd.DataFrame[User]):
    pass


assert_type(pv_pd.DataFrame[User].coerce(pd.DataFrame()), pv_pd.DataFrame[User])
assert_type(UserFrame.coerce(pd.DataFrame()), UserFrame)
assert_type(pv_pl.DataFrame[User].coerce(pl.DataFrame()), pv_pl.DataFrame[User])
assert_type(pv_pl.LazyFrame[User].coerce(pl.LazyFrame()), pv_pl.LazyFrame[User])
