"""Binding contracts for basin hopping."""

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MINIMIZER")

import atomiverse as av
from atomiverse.minimizer import BasinHopping


def test_constructor_exports_and_checks_local():
    assert av.BasinHopping is BasinHopping
    with pytest.raises(TypeError, match="CPU Minimize"):
        BasinHopping(None, 1, 1, 42, 50)
    with pytest.raises(ValueError, match="positive"):
        BasinHopping(av.Minimize(), 0, 1, 42, 50)


def test_run_retains_local_and_rejects_negative_budget(argon_frame):
    search = BasinHopping(av.Minimize(), 1, 1, 42, 50)
    with pytest.raises(ValueError, match="nonnegative"):
        search.run(argon_frame, -1)
    with pytest.raises(AttributeError):
        search.attempts = 1
