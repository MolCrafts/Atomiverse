"""Public force averaging from the first Verlet kick."""

import gc

import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse.md import FixAveForce
from atomiverse.md import MD, FixGravity


def test_group_sum_and_initial_kick(argon_frame):
    sim = MD(dt=0.01, units="lj")
    fix = FixAveForce(0.0, None, -0.125, type_id=1)
    sim.set_evaluator(fix)
    sim.set_evaluator(FixGravity(2, 1, 0, 0))
    sim.run(argon_frame, 1)
    atoms = argon_frame["atoms"]
    np.testing.assert_allclose(fix.last_original_force, [2 * sum(atoms["mass"]), 0, 0])
    np.testing.assert_allclose(atoms["vz"], -0.00125 / atoms["mass"])
    with pytest.raises(AttributeError):
        fix.last_original_force = (0, 0, 0)


def test_md_keeps_temporary_evaluator_alive(argon_frame):
    sim = MD(dt=0.01, units="lj")
    sim.set_evaluator(FixAveForce(None, 2, None))
    gc.collect()
    sim.run(argon_frame, 0)
    np.testing.assert_array_equal(argon_frame["atoms"]["fy"], 2)
