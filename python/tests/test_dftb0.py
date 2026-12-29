"""Standalone DFTB0 publication on a reused molpy Frame."""

import molpy
import numpy as np
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv


def test_forces_overwrites_and_publishes_one_result():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([6, 8], dtype=np.uint32))
    atoms.insert("x", np.array([0.0, 1.2]))
    atoms.insert("y", np.array([0.0, 0.15]))
    atoms.insert("z", np.zeros(2))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    method = atv.semiempirical.DFTB0()
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    energy, charges = method.last_energy(), method.last_charges()
    assert frame.meta["energy"] == energy < 0
    assert charges[0] > 0 > charges[1]
    np.testing.assert_array_equal(frame["atoms"]["charge"], charges)
    for key, column in zip(("fx", "fy", "fz"), forces.T, strict=True):
        np.testing.assert_array_equal(frame["atoms"][key], column)
    frame.meta["energy"] = 42.0
    for key in ("fx", "fy", "fz", "charge"):
        frame["atoms"][key] = np.full(2, 42.0)
    np.testing.assert_allclose(method.calc_forces(frame), forces, atol=1e-12, rtol=0)
    assert abs(frame.meta["energy"] - energy) < 1e-12
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-12, rtol=0)
