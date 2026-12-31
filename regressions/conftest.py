"""Shared starting results, and the one way to state and record a check."""

import json
import math
import time
from functools import cache

import numpy as np
import pytest
from catalog import FORCE, Method, State
from suite import SCHEMA

_CHECKS = pytest.StashKey[list]()
_RESULTS = pytest.StashKey["_Results"]()


@pytest.fixture(scope="session")
def baseline():
    """Cache each method's result for its deterministic starting geometry."""

    @cache
    def evaluate(method: Method) -> State:
        state = method(method.system(), FORCE)
        if state.forces is not None:
            state.forces.setflags(write=False)
        return state

    return evaluate


@pytest.fixture
def check(request):
    """``check(name, value, bound, unit)``: the value, or the largest of an array, is at most the bound."""
    records = request.node.stash.setdefault(_CHECKS, [])
    principle = request.module.__doc__.splitlines()[0]

    def within(name: str, value, bound: float, unit: str) -> None:
        value, bound = float(np.max(value)), float(bound)
        good = value <= bound  # false for a value that is not a number
        records.append(
            {
                "name": name,
                "kind": "invariant",
                "value": value if math.isfinite(value) else None,
                "bound": bound,
                "unit": unit,
                "pass": good,
                "justification": principle,
            }
        )
        assert good, f"{name}: {value:.3g} {unit} is above {bound:.3g} {unit}"

    return within


def pytest_addoption(parser):
    parser.addoption("--results", metavar="PATH", help="write every check with its value and bound as JSON")


def pytest_configure(config):
    config.stash[_RESULTS] = _Results()
    config.pluginmanager.register(config.stash[_RESULTS])


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    # A skipped case ends in its setup, and so does one whose shared start fails.
    if hasattr(item, "callspec") and (report.when == "call" or (report.when == "setup" and not report.passed)):
        failed = "wrong_answer" if call.excinfo and call.excinfo.errisinstance(AssertionError) else "error"
        # The report travels to the process that writes the results when pytest runs in several.
        report.regression = {
            "case": item.callspec.id,
            "principle": item.path.stem.removeprefix("test_"),
            "status": "ok" if report.passed else "skipped" if report.skipped else failed,
            "reason": None if report.passed else str(call.excinfo.value),
            "seconds": report.duration,
            "checks": item.stash.get(_CHECKS, []),
        }
    return report


class _Results:
    """Collect the reports of this process, or of all its workers."""

    def __init__(self):
        self.rows = []

    def pytest_runtest_logreport(self, report):
        if hasattr(report, "regression"):
            self.rows.append(report.regression)


def pytest_sessionfinish(session):
    path = session.config.getoption("--results")
    if path and not hasattr(session.config, "workerinput"):  # the workers of pytest-xdist send their reports
        document = {"schema": SCHEMA, "end_unix_s": time.time(), "results": session.config.stash[_RESULTS].rows}
        with open(path, "w", encoding="utf-8") as file:
            json.dump(document, file, indent=1, allow_nan=False)
            file.write("\n")
