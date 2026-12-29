"""One call to MD.run under a prescribed oscillation, compared by tag."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

# LAMMPS 22 Jul 2025 update 4 (2025.7.22.4.0). LJ, periodic prism [0,10)^3,
# unit masses, tags and velocities below, shifted lj/cut 1 1 2.5, skin .001,
# rebuild every step, dt .002, fix nve, fix deform 1 x|xy wiggle .02 .032
# remap x|v flip no units box. run K start 0 stop 16, optionally write_restart
# at 5, read_restart and reissue fixes. thermo_modify norm no. Columns:
# axis, velocity remap, restart, K, lengths and yz xz xy, x-boxlo, v, f,
# signed images, pe, compute pressure NULL virial times volume, full pressure.
PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/deform_wiggle.npy")


def _frame():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(10)
    atoms = molpy.Block()
    points = np.array([[2, 2, 2], [3.2, 2.4, 2.3], [9.974, 9.974, 7], [0.062, 0.062, 4.5]])
    for key, column in zip("xyz", points.T, strict=True):
        atoms.insert(key, column.copy())
        atoms.insert("v" + key, np.array([0.0, 0.0, 6.0, -6.0]) if key != "z" else np.zeros(4))
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
    atoms.insert("type_id", np.ones(4, dtype=np.uint32))
    atoms.insert("mass", np.ones(4))
    frame["atoms"] = atoms
    return frame


def _driver(axis, velocity, offset=0):
    sim = atv.md.MD(dt=0.002, units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.001))
    sim.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, energy_shift=True))
    return sim.set_deform(
        "wiggle", axis=axis, amplitude=0.02, period=0.032, remap="v" if velocity else "x", elapsed_steps=offset
    )


@pytest.mark.parametrize("pin", PINS)
@pytest.mark.parametrize("split", [False, True])
def test_run_wiggle(pin, split):
    axis, velocity, restart, step = map(int, pin[:4])
    frame = _frame()
    sim = _driver(axis, velocity)
    if restart:
        sim.run(frame, restart)
        sim = _driver(axis, velocity, restart)
    if split:
        sim.run(frame, 2)
        sim.run(frame, 0)
    sim.run(frame, step - restart - (2 if split else 0))

    h = np.asarray(frame.box.matrix)
    expected = np.diag(pin[4:7])
    expected[[1, 0, 0], [2, 2, 1]] = pin[7:10]
    np.testing.assert_allclose(h, expected, atol=1e-10, rtol=1e-8)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], np.arange(1, 5))
    for prefix, start in zip(("", "v", "f", "i"), (10, 22, 34, 46), strict=True):
        actual = np.column_stack([atoms[prefix + d] for d in "xyz"])[order].ravel()
        ref = pin[start : start + 12]
        if prefix == "i":
            np.testing.assert_array_equal(actual, ref)
        elif prefix == "f":
            np.testing.assert_allclose(actual[ref != 0], ref[ref != 0], rtol=1e-8, atol=0)
            np.testing.assert_allclose(actual[ref == 0], 0, atol=1e-10, rtol=0)
        else:
            np.testing.assert_allclose(actual, ref, atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(frame.meta["energy"], pin[58], rtol=1e-8, atol=0)
    virial = np.asarray(frame.meta["stress"])
    pressure = (virial + frame.meta["stress_kinetic"]) / np.linalg.det(h)
    np.testing.assert_allclose(virial, pin[59:65], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(pressure, pin[65:71], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"amplitude": 0.1},
        {"period": 1},
        {"amplitude": 1, "period": 1, "remap": "none"},
        {"amplitude": 1, "period": 1, "dt": 1},
        {"amplitude": 1, "period": 1, "rate": 0},
        {"amplitude": 1, "period": 1, "elapsed_steps": -1},
        {"amplitude": 1, "period": 1, "axis": 6},
        {"amplitude": np.nan, "period": 1},
        {"amplitude": 1, "period": 0},
    ],
)
def test_invalid_wiggle_leaves_box_free(kwargs):
    sim = atv.md.MD(dt=0.002, units="lj")
    with pytest.raises(ValueError, match=r"[Ww]iggle"):
        sim.set_deform("wiggle", **kwargs)
    assert sim.set_deform("erate", 0, 0.002) is sim


def test_wiggle_owns_box_exclusively():
    sim = atv.md.MD(dt=0.002, units="lj")
    with pytest.raises(ValueError, match="set_deform"):
        sim.set_deform("trate", 1, 0.002, amplitude=0.1)
    assert sim.set_deform("wiggle", amplitude=0.02, period=0.032) is sim
    with pytest.raises(ValueError, match="box"):
        sim.set_deform("trate", 1, 0.002)


def test_wiggle_registration_closes_after_run():
    sim = atv.md.MD(dt=0.002, units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
    sim.run(_frame(), 1)
    with pytest.raises(RuntimeError, match="already run"):
        sim.set_deform("wiggle", amplitude=0.02, period=0.032)
