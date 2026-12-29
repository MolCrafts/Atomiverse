"""Share only the initial force calculation across physical principles."""

from functools import cache

import pytest
from catalog import FORCE, Method, State


@pytest.fixture(scope="session")
def baseline():
    """Cache each method's result for its deterministic starting geometry."""

    @cache
    def evaluate(method: Method) -> State:
        state = method(method.system(), FORCE)
        state.forces.setflags(write=False)
        return state

    return evaluate
