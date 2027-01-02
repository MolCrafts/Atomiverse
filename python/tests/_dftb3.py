"""Shared DFTB3 frames and checks for live evaluators."""

import atomiverse as atv
import molpy
import numpy as np
import pytest


def _molecule(numbers, xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    for axis, column in zip("xyz", np.array(xyz).T, strict=True):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame


@pytest.fixture
def water():
    return _molecule([8, 1, 1], [[0.0, 0.0, 0.0], [0.98, 0.02, -0.03], [-0.26, 0.96, 0.12]])


@pytest.fixture
def mobile_water(water):
    water.meta["units_style"] = "metal"
    atoms = water["atoms"]
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    atoms.insert("mass", np.array([15.9994, 1.00794, 1.00794]))
    for axis in "xyz":
        atoms[axis] += 5.0
    return water


def _threeob():
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    method.set_convergence(1e-10)
    return method


def _check_snapshot(frame):
    # Compare the driver output with a standalone call at
    # the exported geometry. Keep the signs of all Cartesian components.
    copy = frame.copy()
    expected = _threeob().calc_forces(copy)
    assert frame.meta["energy"] == pytest.approx(copy.meta["energy"], rel=0, abs=1e-5)
    np.testing.assert_allclose(frame["atoms"]["charge"], copy["atoms"]["charge"], rtol=0, atol=1e-5)
    for i, axis in enumerate("xyz"):
        np.testing.assert_allclose(frame["atoms"]["f" + axis], expected[:, i], rtol=0, atol=1e-4)
