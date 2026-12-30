"""Ordered dipole angles through Evaluate and Verlet MD."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp, has_domain

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, hybrid angle sphere dipole,
# periodic 12 cube, newton on, dipole 2.1 63 and 1.3 117, pair zero 3.4 unless
# mixed (lj/cut/dipole/cut 2.5 3.4, epsilon .36 sigma 1.05, arithmetic, shift no).
# run 0, norm no. Last row is run 1, fix nve, dt .001 from rest, unit masses.
# pe, eangle, epair, volume * pressure NULL pair angle, then f and torque in id order.
PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_dipole.npy")
X = np.array([[0.31, 1.18, 3.20], [10.97, 2.04, 2.43], [1.07, 3.24, 4.33], [0.72, 2.37, 2.86]])
MU = np.array([[0.37, -0.23, 0.51], [-0.41, 0.62, 0.17], [0.13, 0.29, -0.54], [-0.19, 0.12, 0.27]])
TAGS = np.array([13, 25, 52, 97], dtype=np.int32)
ANGLES = np.array([[0, 1, 2], [0, 3, 1]])
CASES = ["one", "two", "shared", "mixed", "parallel", "equilibrium", "rotated", "step"]


def sites(case, order=(0, 1, 2, 3), missing=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    order = np.array(order)
    x, mu = X.copy(), MU.copy()
    if case in {"parallel", "equilibrium"}:
        x[0], x[1], mu[0] = [1, 1, 1], [2, 1, 1], [1, 0, 0]
    atoms.insert("tag", TAGS[order])
    atoms.insert("type_id", np.ones(4, dtype=np.uint64))
    atoms.insert("mass", np.ones(4))
    if case == "mixed":
        atoms.insert("charge", np.array([0.7, -0.4, -0.3, 0.0])[order])
    for k, axis in enumerate("xyz"):
        atoms.insert(axis, x[order, k])
        atoms.insert("v" + axis, np.zeros(4))
        if axis != missing:
            atoms.insert("mu" + axis, mu[order, k])
    frame["atoms"] = atoms
    angles = molpy.Block()
    types = np.array([1, 2] if case in {"shared", "mixed"} else [2 if case == "two" else 1])
    rows = np.argsort(order)[ANGLES[types - 1]]
    for key, column in zip("ijk", rows.T, strict=True):
        angles.insert("atom" + key, column.astype(np.uint64))
    angles.insert("type_id", types.astype(np.uint64))
    frame["angles"] = angles
    return frame


def restraint(case="one"):
    return atv.potentials.angle.Dipole(
        [0.0, 2.1, 1.3], np.deg2rad([0, 0 if case == "equilibrium" else 63, 117]).tolist()
    )


def check(frame, case):
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], TAGS)
    forces, torques = [np.column_stack([atoms[prefix + axis] for axis in "xyz"])[order] for prefix in ("f", "tq")]
    meta = frame.meta
    actual = np.r_[
        meta["energy"], meta["energy_angle"], meta["energy_pair"], meta["stress"], forces.ravel(), torques.ravel()
    ]
    expected = PINS[CASES.index(case)]
    np.testing.assert_allclose(actual[expected == 0], 0, atol=1e-14, rtol=0)
    np.testing.assert_allclose(actual[expected != 0], expected[expected != 0], rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-14)
    xyz = np.column_stack([atoms[axis] for axis in "xyz"])[order]
    d = xyz - xyz[0]
    d -= 12 * np.rint(d / 12)
    np.testing.assert_allclose((np.cross(d, forces) + torques).sum(axis=0), 0, atol=1e-14)


@pytest.mark.parametrize("case", ["one", "two", "shared", "parallel", "equilibrium"])
@pytest.mark.parametrize("order", [(0, 1, 2, 3), (2, 3, 1, 0)])
def test_run_ordered_angles(case, order):
    frame = sites(case, order)
    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(restraint(case))
    driver.run(frame)
    check(frame, case)


def test_run_reads_changed_moment_and_ignores_dummy():
    frame = sites("one")
    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(restraint())
    driver.run(frame)
    check(frame, "one")
    frame["atoms"].insert("x", np.array([0.31, 10.97, 7.1, 0.72]))
    for case, moment in (("one", 4 * MU[0]), ("rotated", [0.23, 0.37, 0.51])):
        for axis, value in zip("xyz", moment, strict=True):
            frame["atoms"].insert("mu" + axis, np.array([value, 0, 0, 0]))
        driver.run(frame)
        check(frame, case)


if hasattr(_cpp._Evaluate, "set_neighbor"):

    @pytest.mark.parametrize("reverse", [False, True])
    def test_run_adds_pair_observables(reverse):
        frame = sites("mixed")
        driver = atv.Evaluate(units="lj")
        pair = atv.potentials.pair
        term = pair.LJDipoleCut([pair.LJTypeCoeff(1, 1, 0.36, 1.05)], 2.5, 3.4)
        driver.set_neighbor(atv.neighbor.NeighborList(3.4, 0.3))
        for evaluator in [term, restraint()] if reverse else [restraint(), term]:
            driver.set_evaluator(evaluator)
        driver.run(frame)
        check(frame, "mixed")


if has_domain("md"):

    def test_run_verlet_with_fixed_moments():
        frame = sites("shared")
        driver = atv.md.MD(dt=0.001, units="lj")
        driver.set_evaluator(restraint())
        driver.run(frame, 0)
        check(frame, "shared")
        driver.run(frame, 1)
        check(frame, "step")


@pytest.mark.parametrize("axis", list("xyz"))
def test_run_requires_moment_triple(axis):
    frame = sites("one", missing=axis)
    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(restraint())
    with pytest.raises((ValueError, RuntimeError), match=r"mu|moment"):
        driver.run(frame)


def test_constructor_tables_are_read_only():
    term = restraint()
    assert term.K == [0, 2.1, 1.3]
    np.testing.assert_allclose(term.gamma0, np.deg2rad([0, 63, 117]), rtol=1e-15)
    with pytest.raises(AttributeError):
        term.K = [0]
