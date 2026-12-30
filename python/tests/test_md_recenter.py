"""Unwrapped centers, drift ordering and partial overlap through MD.run."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_POTENTIALS")

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic, atom_style atomic.
# Input below, type 1/2 masses 1/3, shifted lj/cut, neighbor 0.3 bin, every 1
# delay 0 check no, fix nve then fix recenter on IDs 1,2 in units box.
# None = NULL, shift bit 2 = IDs 2,3, bit 4 = all. Each row for steps 1..4 is
# total pe (thermo_modify norm no), gathered x + 10*image, v, f by ID,
# post-COM minus overlap mass fraction * f_rc[1:3], f_rc[1:3], scalar f_rc.
_CASES = [
    (0.0, ("INIT", None, 4.2), 2),
    (1.0, (10.9, None, "INIT"), 2),
    (0.0, ("INIT", "INIT", None), None),
    (1.0, ("INIT", None, "INIT"), 4),
]
_REFERENCE = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/fix_recenter.npy")


def _frame():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(10.0)
    atoms = molpy.Block()
    for name, values in {
        "x": [9.99, 1.19, 2.53],
        "y": [4.0, 4.32, 4.25],
        "z": [4.0, 4.2, 4.41],
        "vx": [4.0, -0.2, 0.1],
        "vy": [0.4, -0.3, 0.2],
        "vz": [-0.1, 0.2, -0.1],
        "mass": [1.0, 3.0, 1.0],
    }.items():
        atoms.insert(name, np.array(values))
    atoms.insert("tag", np.array([1, 2, 3], dtype=np.int32))
    atoms.insert("type_id", np.array([1, 2, 1], dtype=np.uint64))
    atoms.insert("group_mask", np.array([5, 7, 6], dtype=np.uint64))
    for axis in "xyz":
        atoms.insert("i" + axis, np.array([0, int(axis == "x"), 0], dtype=np.int32))
    frame["atoms"] = atoms
    return frame


def _trajectory(case):
    epsilon, target, shift_mask = _CASES[case]
    sim = atv.md.MD(device="cpu", units="lj")
    sim.enable_profiling("off")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.005))
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJCut(epsilon, 1.0, 2.5))
    fix = atv.md.FixRecenter(target, group_mask=1, shift_mask=shift_mask)
    sim.set_observer(fix)
    return sim, fix


def _check(frame, fix, row):
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], [1, 2, 3])
    xyz, images, velocity, force = (
        np.column_stack([atoms[prefix + axis] for axis in "xyz"])[order].ravel() for prefix in ("", "i", "v", "f")
    )
    exact = np.r_[row[0], row[19:28]]
    observed = np.r_[frame.meta["energy"], force]
    np.testing.assert_allclose(observed[exact != 0], exact[exact != 0], rtol=1e-8, atol=0)
    np.testing.assert_allclose(observed[exact == 0], 0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.r_[xyz + 10 * images, velocity], row[1:19], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.r_[fix.com, fix.shift, fix.distance], row[28:], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("case", range(len(_CASES)))
def test_run_matches_each_step_by_tag(case):
    sim, fix = _trajectory(case)
    frame = _frame()
    for row in _REFERENCE[case]:
        sim.run(frame, 1)
        _check(frame, fix, row)
    frame = _frame()
    sim.run(frame, 4)
    _check(frame, fix, _REFERENCE[case, -1])


@pytest.mark.parametrize("measured, moved, expected", [(None, None, None), (1, None, None), (1, 1, None), (1, 2, 2)])
def test_read_only_configuration(measured, moved, expected):
    target = ("INIT", None, 0.0)
    fix = atv.md.FixRecenter(target, group_mask=measured, shift_mask=moved)
    assert fix.target == target
    assert fix.group_mask == measured
    assert fix.shift_mask == expected
    for name in ("target", "group_mask", "shift_mask"):
        with pytest.raises(AttributeError):
            setattr(fix, name, getattr(fix, name))


@pytest.mark.parametrize("target", [("init", 0, 1), (np.inf, 0, 1), (True, 0, 1)])
def test_constructor_rejects_invalid_axis(target):
    with pytest.raises(ValueError, match="FixRecenter"):
        atv.md.FixRecenter(target)


def test_run_zero_initializes_without_translation():
    sim, fix = _trajectory(1)
    frame = _frame()
    sim.run(frame, 0)
    np.testing.assert_array_equal(frame["atoms"]["x"], [9.99, 1.19, 2.53])
    np.testing.assert_array_equal(np.r_[fix.com, fix.shift, fix.distance], np.zeros(7))
    with pytest.raises(AttributeError):
        fix.shift = [0, 0, 0]
    sim.run(frame, 1)
    _check(frame, fix, _REFERENCE[1, 0])


def test_run_requires_explicit_membership():
    sim, _ = _trajectory(0)
    frame = _frame()
    del frame["atoms"]["group_mask"]
    with pytest.raises(ValueError, match=r"atoms\.group_mask"):
        sim.run(frame, 1)


def test_run_rejects_respa():
    sim, _ = _trajectory(0)
    sim.set_respa([2])
    with pytest.raises((ValueError, RuntimeError), match=r"respa|single-rank Verlet"):
        sim.run(_frame(), 1)
