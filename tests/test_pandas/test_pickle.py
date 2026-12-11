"""Tests for pickling DataFrame[Schema] instances."""

import multiprocessing
import pickle
from typing import Annotated, Protocol

import pandas as pd
import pandas.testing as pdt
import pytest

from pavise.pandas import DataFrame
from pavise.validators import Range


class User(Protocol):
    id: int


class Positive(Protocol):
    id: Annotated[int, Range(1, 10)]


class UserFrame(DataFrame[User]):
    pass


def _validated_users() -> DataFrame[User]:
    return DataFrame[User](pd.DataFrame({"id": [1, 2]}))


def test_pickled_dataframe_loads_as_subscripted_class() -> None:
    validated = _validated_users()

    loaded = pickle.loads(pickle.dumps(validated))

    assert type(loaded) is DataFrame[User]
    pdt.assert_frame_equal(pd.DataFrame(loaded), pd.DataFrame({"id": [1, 2]}))


def test_unsubscripted_dataframe_round_trips() -> None:
    plain = DataFrame(pd.DataFrame({"id": [1]}))

    loaded = pickle.loads(pickle.dumps(plain))

    assert type(loaded) is DataFrame
    pdt.assert_frame_equal(pd.DataFrame(loaded), pd.DataFrame({"id": [1]}))


def test_pickled_dataframe_keeps_attrs() -> None:
    validated = _validated_users()
    validated.attrs["source"] = "db"

    loaded = pickle.loads(pickle.dumps(validated))

    assert loaded.attrs == {"source": "db"}


def test_subclass_of_subscripted_dataframe_round_trips() -> None:
    validated = UserFrame(pd.DataFrame({"id": [1]}))

    loaded = pickle.loads(pickle.dumps(validated))

    assert type(loaded) is UserFrame
    pdt.assert_frame_equal(pd.DataFrame(loaded), pd.DataFrame({"id": [1]}))


def test_unpickling_does_not_validate_again() -> None:
    validated = DataFrame[Positive](pd.DataFrame({"id": [1]}))
    # Changed after validation, so validating it again would fail
    validated.loc[0, "id"] = 100

    loaded = pickle.loads(pickle.dumps(validated))

    assert type(loaded) is DataFrame[Positive]
    assert loaded["id"].tolist() == [100]


def test_dataframe_with_local_schema_raises_pickle_error_for_schema() -> None:
    class Local(Protocol):
        id: int

    validated = DataFrame[Local](pd.DataFrame({"id": [1]}))

    with pytest.raises((pickle.PicklingError, AttributeError), match="Local"):
        pickle.dumps(validated)


def test_dataframe_returned_from_worker_process() -> None:
    # spawn, since the worker then has to import the schema by reference
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        loaded = pool.apply(_validated_users)

    assert type(loaded) is DataFrame[User]
    assert loaded["id"].tolist() == [1, 2]
