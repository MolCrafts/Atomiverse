"""Ordered dipole angles through Evaluate."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv


def sites(missing=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([52, 13, 25], dtype=np.int32))
    atoms.insert("type_id", np.ones(3, dtype=np.uint64))
    atoms.insert("mass", np.ones(3))
    xyz = np.array([[1.07, 3.24, 4.33], [0.31, 1.18, 3.20], [10.97, 2.04, 2.43]])
    for k, axis in enumerate("xyz"):
        atoms.insert(axis, xyz[:, k])
        if axis != missing:
            atoms.insert("mu" + axis, np.array([0.0, (0.37, -0.23, 0.51)[k], 0.0]))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for key, index in zip("ijk", (1, 2, 0), strict=True):
        angles.insert("atom" + key, np.array([index], dtype=np.uint64))
    angles.insert("type_id", np.ones(1, dtype=np.uint64))
    frame["angles"] = angles
    return frame


def test_run_ordered_angle():
    frame = sites()
    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(atv.potentials.angle.Dipole([0, 2.1], [0, np.deg2rad(63)]))
    driver.run(frame)
    # Same first row as AngleDipole.LaunchMatchesOrderedDipoleForcesAndTorques.
    assert frame.meta["energy_angle"] == pytest.approx(3.939688166459793, rel=1e-8)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], [13, 25, 52])
    for prefix in ("f", "tq"):
        assert np.column_stack([atoms[prefix + axis] for axis in "xyz"]).shape == (3, 3)
    assert np.asarray(atoms["tqx"])[order[0]] == pytest.approx(-1.2680721063169358, rel=1e-8)


def test_run_requires_moment_triple():
    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(atv.potentials.angle.Dipole([0, 2.1], [0, np.deg2rad(63)]))
    with pytest.raises((ValueError, RuntimeError), match=r"mu|moment"):
        driver.run(sites(missing="z"))


def test_constructor_tables_are_read_only():
    term = atv.potentials.angle.Dipole([0, 2.1], [0, np.deg2rad(63)])
    assert term.K == [0, 2.1]
    np.testing.assert_allclose(term.gamma0, np.deg2rad([0, 63]), rtol=1e-15)
    with pytest.raises(AttributeError):
        term.K = [0]
