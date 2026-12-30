"""Temperature replica exchange on public molpy frames."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_MD", "ATV_BUILD_PATH")


@pytest.mark.parametrize(
    "override",
    [
        {"temperatures": [1]},
        {"temperatures": [1, 1]},
        {"temperatures": [0, 2]},
        {"temperatures": [1, np.inf]},
        {"dt": np.nan},
        {"dt": 0},
        {"steps_per_exchange": 0},
        {"thermostat_tau": -1},
        {"units": "bogus"},
    ],
)
def test_constructor_rejects_invalid_parameters(override):
    with pytest.raises(ValueError, match=r"unknown style|temperatures|dt|steps_per_exchange|thermostat_tau"):
        atv.md.Remd(**({"temperatures": [1, 2], "dt": 0.001, "units": "lj"} | override))


def test_run_requires_evaluator_and_bond_topology_for_spring(bonded_frame, argon_frame):
    driver = atv.md.Remd([1, 2], 0.001, units="lj")
    with pytest.raises(ValueError, match="set_evaluator"):
        driver.run(bonded_frame, 1)
    driver.set_evaluator(atv.potentials.bond.Harmonic([], []))
    with pytest.raises(ValueError, match="type_id"):
        driver.run(bonded_frame, 1)
    with pytest.raises(ValueError, match="bonds"):
        driver.run(argon_frame, 1)


@pytest.mark.parametrize("rounds, attempts", [(3, 5), (4, 6)])
def test_run_restarts_streams_and_writes_cold_geometry(bonded_frame, rounds, attempts):
    driver = atv.md.Remd([1, 2, 3, 4], 0.001, 5, 7, 0.1, "lj")
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.5], [1.0]))
    bonded_frame["atoms"]["vx"] = np.arange(4, dtype=float)
    bonded_frame["atoms"]["fx"] = np.arange(4, dtype=float) + 2
    replay = bonded_frame.copy()
    x = np.asarray(replay["atoms"]["x"]).copy()
    driver.run(bonded_frame, rounds)
    accepts = driver.exchange_accepts
    assert driver.exchange_attempts == attempts
    assert not np.array_equal(x, bonded_frame["atoms"]["x"])
    assert np.isfinite(bonded_frame.meta["energy"])
    for key in ("vx", "fx"):
        np.testing.assert_array_equal(bonded_frame["atoms"][key], replay["atoms"][key])
    driver.run(replay, rounds)
    assert driver.exchange_attempts == attempts
    assert driver.exchange_accepts == accepts
    for key in "xyz":
        np.testing.assert_array_equal(bonded_frame["atoms"][key], replay["atoms"][key])
    with pytest.raises(AttributeError):
        driver.exchange_accepts = 0


@pytest.mark.parametrize("mass", [0.0, -1.0, np.inf, np.nan, None])
def test_run_rejects_invalid_replica_before_writeback(bonded_frame, mass):
    driver = atv.md.Remd([1, 2], 0.001, units="lj")
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.5], [1.0]))
    atoms = bonded_frame["atoms"]
    if mass is None:
        for axis in "xyz":
            atoms[axis] = np.zeros(4)
    else:
        atoms["mass"] = np.array([mass, 1.0, 1.0, 1.0])
    bonded_frame.meta["energy"] = 42.0
    original = bonded_frame.copy()
    with pytest.raises(ValueError, match="bond" if mass is None else "mass"):
        driver.run(bonded_frame, 1)
    assert bonded_frame.meta["energy"] == 42.0
    assert driver.exchange_attempts == 0
    for axis in "xyz":
        np.testing.assert_array_equal(bonded_frame["atoms"][axis], original["atoms"][axis])


def _dimer(bonded):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    for axis, delta in zip("xyz", (0.75, 1.0, 0.0), strict=True):
        atoms.insert(axis, 6 + np.array([0.5, -0.5]) * delta)
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint32))
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    frame["atoms"] = atoms
    if bonded:
        bonds = molpy.Block()
        for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
            bonds.insert(key, np.array([value], dtype=np.uint32))
        frame["bonds"] = bonds
    return frame


@pytest.mark.parametrize("bonded,reverse", [(False, False), (True, False), (True, True)])
def test_run_matches_canonical_dimer(bonded, reverse):
    # Independent scalar Verlet solution in LJ units, Sugita & Okamoto (1999),
    # doi:10.1016/S0009-2614(99)01123-9. mt19937(7 ^ (slot+1)) draws two
    # Gaussian triples. Normalize their difference to |v|=sqrt(3T/2).
    # mt19937_64(7) draws once per edge. exp(-dt/tau) rounds to one.
    # For d=x0-x1, q=|d|^-6, c=2.5^-6, U=4w(q²-q-c²+c)+K(|d|-1)².
    # Rows hold counts, d, v0, -grad U, energies and d⊗F, 2v⊗v.
    reference = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/remd.npy")[int(bonded)]
    frame = _dimer(bonded)
    driver = atv.md.Remd([1, 2, 4, 8], 0.02, 1, 7, 1e30, "lj")
    terms = [atv.potentials.pair.LJCut(1.0, 1.0, 2.5, s12=0.5 if bonded else 1.0)]
    if bonded:
        terms.append(atv.potentials.bond.Harmonic([2.5], [1.0]))
    for term in reversed(terms) if reverse else terms:
        driver.set_evaluator(term)
    driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.01))
    for step, slots in enumerate(reference):
        driver.run(frame, 1, continue_run=step > 0)
        assert (driver.exchange_attempts, driver.exchange_accepts) == tuple(slots[0, :2])
        for index, row in enumerate(slots):
            slot = driver.slot_frame(index)
            atoms = slot["atoms"]
            np.testing.assert_array_equal(atoms["tag"], [1, 2])
            for prefix, values, center in (("", row[2:5], 6), ("v", row[5:8], 0), ("f", row[8:11], 0)):
                for axis, value in zip("xyz", values, strict=True):
                    expected = value * (0.5 if not prefix else 1)
                    np.testing.assert_allclose(
                        np.asarray(atoms[prefix + axis]) - center, [expected, -expected], rtol=1e-8, atol=0
                    )
                    if index == 0 and not prefix:
                        np.testing.assert_array_equal(frame["atoms"][axis], atoms[axis])
            for meta in (slot.meta, frame.meta) if index == 0 else (slot.meta,):
                for key, value in zip(
                    ("energy_pair", "energy_bond", "energy", "kinetic", "conserved"), row[11:16], strict=True
                ):
                    assert meta[key] == pytest.approx(value, rel=1e-8, abs=0 if value else 1e-10)
                assert abs(meta["thermostat_energy"]) <= 1e-10
                np.testing.assert_allclose(meta["stress"], row[16:22], rtol=1e-8, atol=0)
                np.testing.assert_allclose(meta["stress_kinetic"], row[22:], rtol=1e-8, atol=0)


@pytest.mark.parametrize("temperatures,rest,attempts", [([1, 2], 1, 1), ([1, 2, 4, 8], 3, 6)])
def test_run_continues_thermostats_streams_and_schedule(temperatures, rest, attempts):
    driver = atv.md.Remd(temperatures, 0.002, 5, 7, 0.1, "lj")
    driver.set_neighbor(atv.neighbor.NeighborList(2.5))
    driver.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, s12=0.5))
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.5], [1.0]))
    frame = _dimer(True)
    replay = frame.copy()
    driver.run(frame, 1)
    driver.run(frame, rest, continue_run=True)
    assert driver.exchange_attempts == attempts
    accepted = driver.exchange_accepts
    slots = [driver.slot_frame(i) for i in range(len(temperatures))]
    driver.run(replay, 1 + rest)
    assert driver.exchange_attempts == attempts
    assert driver.exchange_accepts == accepted
    for index, expected in enumerate(slots):
        actual = driver.slot_frame(index)
        for key in ("x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz"):
            np.testing.assert_array_equal(actual["atoms"][key], expected["atoms"][key])
        assert actual.meta["thermostat_energy"] != 0
        for key in (
            "energy",
            "energy_pair",
            "energy_bond",
            "kinetic",
            "stress",
            "stress_kinetic",
            "thermostat_energy",
            "conserved",
        ):
            np.testing.assert_array_equal(actual.meta[key], expected.meta[key])
        assert actual.meta["conserved"] == pytest.approx(
            actual.meta["energy"] + actual.meta["kinetic"] + actual.meta["thermostat_energy"], rel=1e-12, abs=1e-12
        )


def test_run_requires_covered_list_and_copies_typed_settings():
    driver = atv.md.Remd([1, 2], 0.001, 1, units="lj")
    frame = _dimer(False)
    pair = atv.potentials.pair.LJCut([atv.potentials.pair.LJTypeCoeff(0, 0, 1, 1, 2.5)], 2.5, energy_shift=False)
    pair.set_tail_correction(True)
    driver.set_evaluator(atv.potentials.pair.LJCut(0, 1, 2.5))
    driver.set_evaluator(pair)
    pair.set_tail_correction(False)
    with pytest.raises(RuntimeError, match=r"set_neighbor|NeighborList"):
        driver.run(frame, 1)
    driver.set_neighbor(atv.neighbor.NeighborList(2.4, 0.3))
    with pytest.raises(RuntimeError, match="cutoff"):
        driver.run(frame, 1)
    driver.set_neighbor(atv.neighbor.NeighborList(2.5))
    driver.run(frame, 1)
    r = np.linalg.norm([np.diff(frame["atoms"][axis])[0] for axis in "xyz"])
    # Integrated 12-6 tail at g(r)=1, N=2 and volume 12³.
    c = 2.5**-3
    tail = 8 * np.pi * 4 * (c**3 - 3 * c) / (9 * 12**3)
    assert frame.meta["energy"] == pytest.approx(4 * (r**-12 - r**-6) + tail, rel=1e-8, abs=0)


def test_rejected_replacements_preserve_trajectory_and_settings():
    driver = atv.md.Remd([1, 2, 4, 8], 0.001, 1, units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(2.5))
    pair = atv.potentials.pair.LJCut(1, 1, 2.5)
    driver.set_evaluator(pair)
    frame = _dimer(False)
    replay = frame.copy()
    driver.run(frame, 1)
    accepts = driver.exchange_accepts
    hot = driver.slot_frame(3)

    with pytest.raises(ValueError, match="skin"):
        driver.set_neighbor(atv.neighbor.NeighborList(2.5, -0.1))
    for cutoff, skin in [(-1, 0.3), (np.nan, 0.3), (1e308, 1e308)]:
        with pytest.raises(RuntimeError, match="cutoff"):
            driver.set_neighbor(atv.neighbor.NeighborList(cutoff, skin))
    for epsilon, sigma, cutoff in [
        (np.nan, 1, 2.5),
        (-1, 1, 2.5),
        (1, np.inf, 2.5),
        (1, 0, 2.5),
        (1, 1, np.nan),
        (1, 1, -2.5),
        (1, 1, 0),
    ]:
        with pytest.raises(ValueError, match="LJCut"):
            driver.set_evaluator(atv.potentials.pair.LJCut(epsilon, sigma, cutoff))
    for weight in ("s12", "s13", "s14"):
        with pytest.raises(ValueError, match="weight"):
            driver.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, **{weight: np.nan}))
    pair.set_r4_attraction([atv.potentials.pair.R4TypeCoeff(0, 0, 1, 1, 2.5)])
    with pytest.raises(ValueError, match="per-type"):
        driver.set_evaluator(pair)
    with pytest.raises(ValueError, match="same length"):
        driver.set_evaluator(atv.potentials.bond.Harmonic([1.0], []))

    assert (driver.exchange_attempts, driver.exchange_accepts) == (2, accepts)
    np.testing.assert_array_equal(driver.slot_frame(3)["atoms"]["x"], hot["atoms"]["x"])
    driver.run(frame, 1, continue_run=True)
    assert driver.exchange_attempts == 3
    driver.run(replay, 2)
    np.testing.assert_array_equal(replay["atoms"]["x"], frame["atoms"]["x"])


def test_slot_frame_is_detached_and_requires_current_trajectory():
    driver = atv.md.Remd([1, 2], 0.001, 1, units="lj")
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.5], [1.0]))
    frame = _dimer(True)
    with pytest.raises(RuntimeError, match="run"):
        driver.slot_frame(0)
    driver.run(frame, 1)
    for index in (-1, 2):
        with pytest.raises(IndexError):
            driver.slot_frame(index)
    slot = driver.slot_frame(0)
    slot["atoms"]["x"] = np.zeros(2)
    slot.meta["energy"] = 42.0
    np.testing.assert_array_equal(driver.slot_frame(0)["atoms"]["x"], frame["atoms"]["x"])
    assert driver.slot_frame(0).meta["energy"] == frame.meta["energy"]
    with pytest.raises(ValueError, match="bonds"):
        driver.run(_dimer(False), 1)
    with pytest.raises(ValueError, match="unchanged"):
        driver.run(frame.copy(), 1, continue_run=True)
    frame.meta["units_style"] = "metal"
    with pytest.raises(ValueError, match="unchanged"):
        driver.run(frame, 1, continue_run=True)
    frame.meta["units_style"] = "lj"
    driver.run(frame, 1, continue_run=True)
    assert driver.exchange_attempts == 1
    frame["atoms"]["x"] = np.zeros(2)
    with pytest.raises(ValueError, match="unchanged"):
        driver.run(frame, 1, continue_run=True)
    driver.set_evaluator(atv.potentials.bond.Harmonic([3.0], [1.0]))
    with pytest.raises(RuntimeError, match="run"):
        driver.slot_frame(0)
    with pytest.raises(ValueError, match="unchanged"):
        driver.run(frame, 1, continue_run=True)


def test_run_continues_in_source_units_and_preserves_caller_columns():
    frame = _dimer(True)
    frame.meta["units_style"] = "metal"
    frame["atoms"]["vx"] = np.array([0.25, -0.5])
    frame["atoms"]["fx"] = np.array([-1.25, 1.25])
    frame = atv.units.convert(frame, "si")
    original = frame.copy()
    driver = atv.md.Remd([200, 600], 0.0001, 2, 7, 0.1, "metal")
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.5], [1.0]))
    driver.run(frame, 1)
    driver.run(frame, 1, continue_run=True)
    cold = driver.slot_frame(0)
    assert cold.meta["units_style"] == frame.meta["units_style"] == "si"
    assert cold.meta["energy"] == frame.meta["energy"]
    for key in ("vx", "fx", "mass"):
        np.testing.assert_array_equal(original["atoms"][key], frame["atoms"][key])
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"][axis], cold["atoms"][axis])
