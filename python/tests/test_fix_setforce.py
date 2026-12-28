"""Force replacement and live totals across Verlet calls."""

import numpy as np
import pytest

from atomiverse.md import FixSetForce
from atomiverse.md import MD, FixGravity


def test_original_force_and_continuation(argon_frame, n_atoms):
    sim = MD(dt=0.01, units="lj")
    fix = FixSetForce(0, None, -0.1, type_id=1)
    assert fix.device == "cpu"
    with pytest.raises(AttributeError):
        fix.original_force = (0, 0, 0)
    sim.set_evaluator(FixGravity(2, 1, 0, 0))
    sim.set_evaluator(fix)
    for step in range(3):
        sim.run(argon_frame, int(step > 0))
        atoms = argon_frame["atoms"]
        np.testing.assert_allclose(fix.original_force, [2 * 39.948 * n_atoms, 0, 0])
        np.testing.assert_array_equal(atoms["fx"], 0)
        np.testing.assert_allclose(atoms["vz"], -0.001 * step / 39.948)
