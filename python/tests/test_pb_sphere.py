"""Fixed spherical reaction field through the borrowed Evaluate interface."""

import gc

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse.potentials import PbSphere
from gb_obc_helpers import _frame


def test_single_point_requires_charge():
    assert atv.potentials.PbSphere is PbSphere
    with pytest.raises((RuntimeError, ValueError), match="charge"):
        atv.single_point(_frame(missing="charge"), PbSphere([5] * 3, 4, 1, 2, 0, 4))


def test_run_retains_temporary_and_rechecks_boundary():
    driver = atv.Evaluate(units="real").set_evaluator(
        PbSphere([5] * 3, 4, 2, 2, 0.2, 12)
    )
    gc.collect()
    frame = _frame()
    driver.run(frame)
    assert frame.meta["energy"] < 0
    np.testing.assert_array_equal(frame["atoms"]["tag"], [12, 7])
    for distance in (4, 5):
        with pytest.raises(ValueError, match="strictly inside"):
            driver.run(_frame(distance=distance))


def test_single_point_matched_unscreened_reaction_vanishes():
    frame = _frame()
    atv.single_point(frame, PbSphere([5] * 3, 4, 2, 2, 0, 12))
    assert frame.meta["energy"] == 0
    for key in ("fx", "fy", "fz"):
        np.testing.assert_array_equal(frame["atoms"][key], 0)
