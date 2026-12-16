"""A property that always fails, to check how the scheduled workflow reports failures.

The workflow runs it alone when dispatched with self_test; elsewhere it is skipped.
"""

import os

import pytest
from hypothesis import given
from hypothesis import strategies as st


@pytest.mark.skipif(
    os.environ.get("PAVISE_PBT_SELF_TEST") != "1", reason="only for the workflow's self test"
)
@given(st.integers())
def test_self_test_fails(value: int):
    assert value < 10
