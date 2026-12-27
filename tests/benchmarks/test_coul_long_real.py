"""Unit checks for the component gate on an energy, two forces and a virial."""

from importlib import import_module

import numpy as np
import pytest

check = import_module("regressions.longrange.coul-long-real.replay").check


def test_check_accepts_roundoff_and_exact_zero():
    ref = np.linspace(-1, 1, 13)
    actual = ref * (1 + 9e-9)
    actual[6] = 1e-12
    check("roundoff", actual, ref)


@pytest.mark.parametrize("index", range(13))
def test_check_rejects_one_bad_component(index):
    ref = np.full(13, -1e-10)
    actual = ref.copy()
    actual[index] *= 1 + 1.01e-8
    with pytest.raises(AssertionError):
        check("one component", actual, ref)


def test_check_rejects_nonfinite_force():
    ref = np.ones(13)
    actual = ref.copy()
    actual[2] = np.nan
    with pytest.raises(ValueError):
        check("nonfinite", actual, ref)
