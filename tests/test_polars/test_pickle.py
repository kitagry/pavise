"""Tests for pickling DataFrame[Schema] and LazyFrame[Schema] instances."""

import multiprocessing
import pickle
from typing import Annotated, Any, Protocol

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pavise.polars import DataFrame, LazyFrame
from pavise.validators import Range


class User(Protocol):
    id: int


class Positive(Protocol):
    id: Annotated[int, Range(1, 10)]


class UserFrame(DataFrame[User]):
    pass


class UserLazyFrame(LazyFrame[User]):
    pass


def _validated_users() -> DataFrame[User]:
    return DataFrame[User](pl.DataFrame({"id": [1, 2]}))


def _validated_lazy_users() -> LazyFrame[User]:
    return LazyFrame[User](pl.LazyFrame({"id": [1, 2]}))


def _unsubscripted_lazy_users() -> LazyFrame[Any]:
    return LazyFrame(pl.LazyFrame({"id": [1, 2]}))


def test_pickled_dataframe_loads_as_subscripted_class() -> None:
    validated = _validated_users()

    loaded = pickle.loads(pickle.dumps(validated))

    assert type(loaded) is DataFrame[User]
    assert_frame_equal(pl.DataFrame(loaded), pl.DataFrame({"id": [1, 2]}))


def test_unsubscripted_dataframe_round_trips() -> None:
    plain = DataFrame(pl.DataFrame({"id": [1]}))

    loaded = pickle.loads(pickle.dumps(plain))

    assert type(loaded) is DataFrame
    assert_frame_equal(pl.DataFrame(loaded), pl.DataFrame({"id": [1]}))


def test_subclass_of_subscripted_dataframe_round_trips() -> None:
    validated = UserFrame(pl.DataFrame({"id": [1]}))

    loaded = pickle.loads(pickle.dumps(validated))

    assert type(loaded) is UserFrame
    assert_frame_equal(pl.DataFrame(loaded), pl.DataFrame({"id": [1]}))


def test_unpickling_does_not_validate_again() -> None:
    validated = DataFrame[Positive](pl.DataFrame({"id": [1]}))
    # Changed after validation, so validating it again would fail
    validated[0, "id"] = 100

    loaded = pickle.loads(pickle.dumps(validated))

    assert type(loaded) is DataFrame[Positive]
    assert loaded["id"].to_list() == [100]


def test_dataframe_with_local_schema_raises_pickle_error_for_schema() -> None:
    class Local(Protocol):
        id: int

    validated = DataFrame[Local](pl.DataFrame({"id": [1]}))

    with pytest.raises((pickle.PicklingError, AttributeError), match="Local"):
        pickle.dumps(validated)


def test_dataframe_returned_from_worker_process() -> None:
    # spawn, since the worker then has to import the schema by reference
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        loaded = pool.apply(_validated_users)

    assert type(loaded) is DataFrame[User]
    assert loaded["id"].to_list() == [1, 2]


def test_pickled_lazyframe_loads_as_subscripted_class() -> None:
    validated = _validated_lazy_users()

    loaded = pickle.loads(pickle.dumps(validated))

    assert type(loaded) is LazyFrame[User]
    assert_frame_equal(loaded.collect(), pl.DataFrame({"id": [1, 2]}))


def test_unsubscripted_lazyframe_round_trips() -> None:
    plain = _unsubscripted_lazy_users()

    loaded = pickle.loads(pickle.dumps(plain))

    assert type(loaded) is LazyFrame
    assert_frame_equal(loaded.collect(), pl.DataFrame({"id": [1, 2]}))


def test_subclass_of_subscripted_lazyframe_round_trips() -> None:
    validated = UserLazyFrame(pl.LazyFrame({"id": [1]}))

    loaded = pickle.loads(pickle.dumps(validated))

    assert type(loaded) is UserLazyFrame
    assert_frame_equal(loaded.collect(), pl.DataFrame({"id": [1]}))


def test_lazyframe_with_local_schema_raises_pickle_error_for_schema() -> None:
    class Local(Protocol):
        id: int

    validated = LazyFrame[Local](pl.LazyFrame({"id": [1]}))

    with pytest.raises((pickle.PicklingError, AttributeError), match="Local"):
        pickle.dumps(validated)


def test_lazyframe_returned_from_worker_process() -> None:
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        loaded = pool.apply(_validated_lazy_users)

    assert type(loaded) is LazyFrame[User]
    assert_frame_equal(loaded.collect(), pl.DataFrame({"id": [1, 2]}))


def test_unsubscripted_lazyframe_returned_from_worker_process() -> None:
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        loaded = pool.apply(_unsubscripted_lazy_users)

    assert type(loaded) is LazyFrame
    assert_frame_equal(loaded.collect(), pl.DataFrame({"id": [1, 2]}))
