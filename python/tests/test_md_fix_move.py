"""Prescribed Cartesian motion, full pair forces and periodic images."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

# LAMMPS 2025-07-22, units lj, periodic [0,10)^3, initial state below by tag.
# pair_style lj/cut 3, pair_coeff * * 0.8 1, pair_modify shift yes, timestep 0.005.
# fix move linear u units box and fix setforce 0 0 0 on type 1, fix nve on type 2.
# neighbor skin bin, neigh_modify every 1 delay 0 check yes (no at skin 0.001).
# run 0 then the chunks below. One row per output, in case order: unnormalized
# thermo pe, gather_atoms unwrapped x, signed images, v, f (xyz per tag),
# then the three incoming force sums from fix setforce.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/fix_move.npy")
_U = np.array([0.4, -0.2, 0.1])


def _frame(cross=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(10.0)
    atoms = molpy.Block()
    order = [2, 0, 3, 1]
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32)[order])
    atoms.insert("type_id", np.array([1, 1, 2, 2], dtype=np.uint64)[order])
    atoms.insert("mass", np.array([2, 2, 1.5, 1.5])[order])
    x = np.array([[9.999, 3, 4], [2.2, 0.0005 if cross else 4, 4.5], [1.1, 3.3, 4.2], [1.7, 2.3, 4.8]])
    first = [-0.01, -800, -0.03] if cross else [0.01, 0.02, -0.03]
    v = np.array([first, [0.04, -0.06, -0.02], [-0.02, 0.03, 0.01], [0.05, -0.02, 0.04]])
    for i, axis in enumerate("xyz"):
        atoms.insert(axis, x[order, i])
        atoms.insert("v" + axis, v[order, i])
        atoms.insert("i" + axis, np.array([0, -int(i == 2), 0, 0], dtype=np.int32)[order])
    frame["atoms"] = atoms
    return frame


def _driver(skin=0.3, sign=1, integrator=None):
    sim = atv.md.MD(device="cpu", units="lj")
    sim.enable_profiling("off")
    sim.set_integrator(integrator or atv.md.integrator.VelocityVerlet(0.005))
    sim.set_neighbor(atv.neighbor.NeighborList(3, skin))
    sim.set_evaluator(atv.potentials.pair.LJCut(0.8, 1, 3, energy_shift=True))
    sim.set_observer(atv.md.FixMove(*(sign * _U), type_id=1))
    return sim


@pytest.mark.parametrize(
    "start,skin,cross,sign,chunks",
    [
        (0, 0.3, False, 1, [10]),
        (2, 0.3, False, 1, [1, 2, 3, 4]),
        (7, 0.001, False, 1, [1, 2, 3, 4]),
        (12, 0.001, True, 1, [1, 2, 3, 4]),
        (17, 0.001, True, -1, [1, 2, 3, 4]),
    ],
)
def test_run_matches_prescribed_and_mobile_rows(start, skin, cross, sign, chunks):
    sim = _driver(skin, sign)
    frame = _frame(cross)
    for row, count in enumerate([0, *chunks], start):
        sim.run(frame, count)
        atoms = frame["atoms"]
        np.testing.assert_array_equal(atoms["tag"], [3, 1, 4, 2])
        order = np.argsort(atoms["tag"])
        x, image, v, f = [np.column_stack([atoms[p + k] for k in "xyz"])[order] for p in ("", "i", "v", "f")]
        ref = _PINS[row]
        if skin == 0.001:
            np.testing.assert_array_equal(image.ravel(), ref[13:25])
        np.testing.assert_array_equal(f[:2], 0)
        assert np.any(f[2:] != 0)
        actual = np.r_[frame.meta["energy"], (x + 10 * image).ravel(), v.ravel(), f.ravel(), -f[2:].sum(axis=0)]
        expected = np.r_[ref[:13], ref[25:]]
        tolerance = np.where(expected == 0, 1e-10, 1e-8 * np.maximum(1, abs(expected)))
        tolerance[0] = abs(expected[0]) * 1e-8
        nonzero_force = expected[25:37] != 0
        tolerance[25:37][nonzero_force] = abs(expected[25:37][nonzero_force]) * 1e-8
        np.testing.assert_array_less(abs(actual - expected), tolerance)


def test_constructor_exposes_immutable_motion():
    move = atv.md.FixMove(0.5, -1, 0, 0)
    assert (move.device, move.vx, move.vy, move.vz, move.type_id) == ("cpu", 0.5, -1, 0, 0)
    with pytest.raises(AttributeError):
        move.vx = 2
    with pytest.raises(ValueError, match="finite"):
        atv.md.FixMove(0, np.inf, 0, 1)
    with pytest.raises(ValueError, match="type_id"):
        atv.md.FixMove(0, 0, 0, -1)


def test_set_observer_owns_both_phases_and_supplies_timestep():
    move = atv.md.FixMove(1, 0, 0, 1)
    sim = atv.md.MD(units="lj")
    with pytest.raises(TypeError):
        sim.set_evaluator(move)
    assert move.timestep is None
    sim.set_observer(move)
    with pytest.raises(ValueError, match="already attached"):
        atv.md.MD(units="lj").set_observer(move)
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.005))
    sim.set_neighbor(atv.neighbor.NeighborList(3, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJCut(0.8, 1, 3))
    sim.run(_frame(), 0)
    assert move.timestep == 0.005


def test_run_restarts_origins_for_another_frame():
    sim = _driver()
    previous = _frame()
    sim.run(previous, 10)
    frame = _frame()
    frame["atoms"]["x"] = np.asarray(frame["atoms"]["x"]) - 0.5
    sim.run(frame, 1)
    atoms = frame["atoms"]
    assert atoms["x"][1] == pytest.approx(9.501, abs=1e-12)
    with pytest.raises(RuntimeError, match="already run"):
        sim.set_observer(atv.md.FixMove(0, 0, 0, 2))


def test_run_disjoint_motions_hold_stationary_axes():
    sim = _driver()
    sim.set_observer(atv.md.FixMove(0, 0, 0, 2))
    frame = _frame()
    original = np.array(frame["atoms"]["x"])
    sim.run(frame, 2)
    atoms = frame["atoms"]
    np.testing.assert_array_equal(atoms["x"][[0, 2]], original[[0, 2]])
    for key in ("vx", "vy", "vz", "fx", "fy", "fz"):
        np.testing.assert_array_equal(atoms[key][[0, 2]], 0)


def test_run_rejects_duplicate_motion():
    sim = _driver()
    sim.set_observer(atv.md.FixMove(0, 0, 0, 1))
    with pytest.raises(ValueError, match="one motion"):
        sim.run(_frame(), 0)


def test_run_rejects_empty_selection():
    sim = _driver()
    sim.set_observer(atv.md.FixMove(0, 0, 0, 3))
    with pytest.raises(RuntimeError, match="no atoms"):
        sim.run(_frame(), 0)


def test_run_rejects_displacement_cap():
    sim = _driver(integrator=atv.md.integrator.NVELimit(0.005, 1))
    with pytest.raises(ValueError, match="VelocityVerlet"):
        sim.run(_frame(), 0)


def test_run_rejects_global_velocity_update():
    sim = _driver()
    sim.set_thermostat(atv.md.thermostat.TempRescale(1, 1, 1, 0.01, 0.5))
    with pytest.raises(ValueError, match="global update"):
        sim.run(_frame(), 0)


def test_run_rejects_late_force_writer():
    sim = _driver()
    sim.set_thermostat(atv.md.thermostat.Langevin(1, 1, 0.1, 0.005, 42))
    with pytest.raises(ValueError, match="after force projection"):
        sim.run(_frame(), 0)


def test_run_requires_type_column():
    frame = _frame()
    atoms = molpy.Block()
    for key in ("x", "y", "z", "mass", "tag"):
        atoms.insert(key, np.asarray(frame["atoms"][key]).copy())
    frame["atoms"] = atoms
    with pytest.raises(RuntimeError, match="type_id"):
        _driver().run(frame, 0)


def test_run_rejects_duplicate_tags():
    frame = _frame()
    frame["atoms"]["tag"] = np.array([3, 1, 4, 1], dtype=np.int32)
    with pytest.raises((RuntimeError, ValueError), match="tag"):
        _driver().run(frame, 0)
