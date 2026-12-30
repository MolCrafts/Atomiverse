"""Signed exponential torsions through the public Frame interface."""

from math import radians

import atomiverse as atv
import molpy
import numpy as np
import pytest


@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_run_torsion(driver_type):
    # The planar four-atom case in DihedralCosineShiftExp.LaunchMatchesPeriodicEnergiesForcesAndVirials.
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12, 13, 14])
    atoms = molpy.Block()
    atoms.insert("x", np.array([11.5, 11.5, 0.5, 0.5]))
    atoms.insert("y", np.array([6.0, 5.0, 5.0, 6.0]))
    atoms.insert("z", np.full(4, 4.0))
    atoms.insert("mass", np.ones(4))
    atoms.insert("tag", np.array([7, 10, 13, 16], dtype=np.int32))
    frame["atoms"] = atoms
    torsions = molpy.Block()
    for i, axis in enumerate("ijkl"):
        torsions.insert("atom" + axis, np.array([i], dtype=np.uint32))
    torsions.insert("type_id", np.array([0], dtype=np.uint32))
    frame["dihedrals"] = torsions

    driver = driver_type(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.dihedral.CosineShiftExp(umin=[2], phi0=[radians(37)], a=[2.5]))
    if driver_type is atv.md.MD:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.run(frame, 0)
    else:
        driver.run(frame)

    assert frame.meta["energy_dihedral"] == pytest.approx(-1.515148098171862, rel=1e-8, abs=0)
    assert frame.meta["energy"] == frame.meta["energy_dihedral"]
    assert np.shape(frame.meta["stress"]) == (6,)
    forces = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    assert forces.shape == (4, 3)
    assert forces[np.argmin(frame["atoms"]["tag"]), 2] == pytest.approx(-1.2743426178119583, rel=1e-8, abs=0)


def test_rejects_mismatched_coefficients():
    with pytest.raises(ValueError, match="matching nonempty"):
        atv.potentials.dihedral.CosineShiftExp([2], [], [1])


def test_coefficients_are_read_only():
    term = atv.potentials.dihedral.CosineShiftExp([2], [0.7], [-1])
    for key, value in (("umin", 2), ("phi0", 0.7), ("a", -1)):
        getattr(term, key)[0] = 99
        assert getattr(term, key) == [value]
        with pytest.raises(AttributeError):
            setattr(term, key, [99])
