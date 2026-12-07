"""Drawing examples in tests that only need one, without shrinking it."""

from typing import Any

from hypothesis import Phase, given, settings
from hypothesis import strategies as st

# find() shrinks the example it finds and, on Python before 3.12, traces every line to explain
# it, which is slow and checks nothing a test needing just one example cares about
FIRST = settings(max_examples=1, database=None, deadline=None, phases=[Phase.generate])


def first_example(strategy: st.SearchStrategy[Any]) -> Any:
    """The first valid example of ``strategy``, as ``find(strategy, lambda _: True)`` finds it.

    An error raised while drawing it is raised here.
    """
    drawn: list[Any] = []

    @FIRST
    @given(strategy)
    def take(example: Any) -> None:
        drawn.append(example)

    take()
    return drawn[0]
