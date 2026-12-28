"""Local gravity registration and continuation without charge columns."""

import gc

import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse.neighbor import NeighborList
from atomiverse.md import MD, FixGravity


def test_gravity_lifetime_and_continuation(argon_frame):
    sim = MD(dt=0.01, units="lj")
    sim.set_neighbor(NeighborList(2.0, 0.5))
    sim.set_evaluator(FixGravity(0.25, 0, 0, -2))
    gc.collect()
    sim.run(argon_frame, 0)
    np.testing.assert_allclose(argon_frame["atoms"]["fz"], -0.25 * 39.948)
    for step in (1, 2):
        sim.run(argon_frame, 1)
        np.testing.assert_allclose(argon_frame["atoms"]["vz"], -0.0025 * step)


def test_gravity_requires_explicit_mass_on_each_run(argon_frame, n_atoms):
    sim = MD(dt=0.01, units="lj")
    sim.set_evaluator(FixGravity(0.25, 0, 0, -1))
    del argon_frame["atoms"]["mass"]
    with pytest.raises(RuntimeError, match=r"FixGravity requires atoms\.mass"):
        sim.run(argon_frame, 0)

    argon_frame["atoms"].insert("mass", np.zeros(n_atoms))
    with pytest.raises(ValueError, match="atom 0 has mass 0"):
        sim.run(argon_frame, 0)
    del argon_frame["atoms"]["mass"]
    argon_frame["atoms"].insert("mass", np.ones(n_atoms))
    sim.run(argon_frame, 0)
    np.testing.assert_array_equal(argon_frame["atoms"]["fz"], -0.25)
    del argon_frame["atoms"]["mass"]
    with pytest.raises(RuntimeError, match=r"FixGravity requires atoms\.mass"):
        sim.run(argon_frame, 0)


def test_gravity_rejects_zero_direction():
    with pytest.raises(ValueError, match="nonzero"):
        FixGravity(1, 0, 0, 0)
