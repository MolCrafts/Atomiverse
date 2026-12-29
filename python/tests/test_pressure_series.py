"""CPU MD.set_pressure_series with laboratory kinetic pressure and delayed flips."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

# LAMMPS 2025.7.22.4.0, periodic prism, inputs below. lj/cut shifted, no tail,
# neighbor .3 bin, every 1 delay 0 check yes. fix deform 1 xy erate rate
# remap v flip yes units box, nvt/sllod temp 1 1 .1 tchain chain tloop 1 psllod no.
# compute lab all temp, compute p all pressure lab, thermo_modify norm no.
# Controls (y1, neigh_modify check) = (8.998,yes), (8.998,no), (8.996,yes).
# Control × deck × step × [step, xy/9, -c_p[1,2,3,6,5,4]/2, lx ly lz yz xz xy, pe,
# dump custom fx fy fz sorted by id]. Step 0 is run 0 with input velocities.
# Steps 1..7 are a continuous run with vx += rate*y at input.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/pressure_series.npy")
_DECKS = [(8.55, 4.955, 0.002, 1, 1), (-1.36, -4.955, 0.002, -1, 3), (8.55, 5 - 18 / 512, 1 / 512, 1, 3)]
_HEADER = "# step strain -pxx* -pyy* -pzz* -pyz* -pxz* -pxy* lx ly lz yz xz xy"


def _system(x, xy, dt, rate, chain, every, path, y=8.998, skin=0.3):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.from_lengths_tilts([10, 9, 8], [xy, 0, 0])
    atoms = molpy.Block()
    for key, values in zip(
        ("x", "y", "z", "vx", "vy", "vz"),
        (
            [x, 4.3, 3.12],
            [y, 0.95, 1.27],
            [3, 3.55, 3.21],
            [0.17, -0.21, 0.32],
            [0.6, -0.31, 0.27],
            [-0.23, 0.11, 0.18],
        ),
        strict=True,
    ):
        atoms.insert(key, np.array(values, dtype=float))
    for key in ("ix", "iy", "iz"):
        atoms.insert(key, np.array([0, int(key == "iy"), 0], dtype=np.int32))
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.ones(3, dtype=np.uint32))
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    frame["atoms"] = atoms
    sim = atv.md.MD(units="lj", device="cpu")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, skin)).set_evaluator(
        atv.potentials.pair.LJCut(1, 1, 2.5, energy_shift=True)
    )
    sim.set_integrator(atv.md.integrator.NvtSllod(1, 0.1, dt, rate, 5, chain))
    assert sim.set_pressure_series(path, every, 2, 5) is sim
    return sim, frame


def _read(path, metadata="# units_style=lj"):
    lines = path.read_text().splitlines()
    assert lines[:2] == [_HEADER, metadata]
    assert all(len(line.split()) == 14 for line in lines[2:])
    return np.loadtxt(path, ndmin=2)


def test_pressure_series_referenced_lj_metadata(tmp_path):
    path = tmp_path / "series"
    sim, frame = _system(*_DECKS[0], 1, path)
    reference = atv.units.ReducedReference('Ar "bulk"\nA', 6.6335209e-26, 3.4e-10, 1.654017e-21)
    atv.units.annotate(frame, "lj", reference=reference)
    sim.run(frame, 0)
    rows = _read(
        path,
        r'# units_style=lj units_lj_identity="Ar \"bulk\"\nA" '
        "units_lj_mass_kg=6.6335209e-26 units_lj_length_m=3.4e-10 units_lj_energy_j=1.654017e-21",
    )
    # 3.4 Å per reduced length, including the tilt.
    np.testing.assert_allclose(rows[0, 8:], np.array([10, 9, 8, 0, 0, 4.955]) * 3.4, rtol=1e-14, atol=0)


@pytest.mark.parametrize("deck", range(3), ids=["forward", "reverse", "tie"])
@pytest.mark.parametrize("steps", [0, 4, 7])
@pytest.mark.parametrize("control", ["deferred", "rebuild", "coincident"])
def test_pressure_series_lab_tensor_and_endpoint(tmp_path, deck, steps, control):
    path = tmp_path / "series"
    deferred, rebuilt, coincident = _PINS[:, deck]
    if control == "deferred":
        # A crossing at step 2 stays unwrapped while the list is reused.
        # At the flip, SLLOD applies the outstanding streaming jump. The
        # reference's deferred remap drops it, so compare the wrapped
        # representative to the every-step rebuild from the flip onward.
        expected = np.concatenate((deferred[:4], rebuilt[4:]))
        sim, frame = _system(*_DECKS[deck], 1, path)
    elif control == "rebuild":
        expected = rebuilt
        sim, frame = _system(*_DECKS[deck], 1, path, skin=0)
    else:
        # A crossing on the flip step has no outstanding jump. One
        # continuous reference with check yes matches all eight rows.
        expected = coincident
        sim, frame = _system(*_DECKS[deck], 1, path, y=8.996)
    sim.run(frame, steps)
    rows = _read(path)
    target = expected[: steps + 1, :14]
    np.testing.assert_array_equal(rows[:, 0], np.arange(steps + 1))
    np.testing.assert_array_less(abs(rows - target), np.where(target == 0, 1e-10, 1e-8 * np.maximum(1, abs(target))))
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], [1, 2, 3])
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])[order]
    endpoint = expected[steps]
    np.testing.assert_allclose(frame.meta["energy"], endpoint[14], rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces, endpoint[15:].reshape(3, 3), rtol=1e-8, atol=0)
    if steps:
        rate = _DECKS[deck][3]
        assert np.sign(rows[-1, 7]) == np.sign(endpoint[7])
        assert rate * rows[3, 13] > 5 and rate * rows[4, 13] < 0
        if deck == 2:
            assert rows[2, 13] == 5
        # The lab signal retains streaming. Neither the virial alone nor
        # adding the peculiar kinetic term gives this large xx component.
        virial = frame.meta["stress"][0]
        peculiar = atoms["vx"] - rate * atoms["y"]
        xx = -rows[-1, 2] * 2 * 720
        assert abs(xx - virial) > 0.1
        assert abs(xx - virial - peculiar @ peculiar) > 0.1


@pytest.mark.parametrize("every", [1, 2])
def test_pressure_series_continues_across_flip(tmp_path, every):
    path = tmp_path / "series"
    sim, frame = _system(*_DECKS[2], every, path)
    sim.run(frame, 7)
    full = _read(path)
    np.testing.assert_array_equal(full[:, 0], np.arange(0, 8, every))
    sim, frame = _system(*_DECKS[2], every, path)
    for steps in (0, 2, 1, 1, 3):
        sim.run(frame, steps)
    np.testing.assert_array_equal(_read(path), full)
