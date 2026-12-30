"""Closed-form exchange and Verlet pins for the two public ladder APIs."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_MD", "ATV_BUILD_PATH")

# Compose the prior slot-to-walker map with (01)(23), (12), ... on the right.
MAPS = [[0, 1, 2, 3], [1, 0, 3, 2], [1, 3, 0, 2], [3, 1, 2, 0], [3, 2, 1, 0]]
TEMPERATURES = [1, 4, 9, 16]


def _ladder(kind, dt, tau, units="lj"):
    if kind == "H":
        return atv.path.HRemd(73, 11, 2, [2, 4, 6, 8], 1, dt, 1, 11, tau, units)
    driver = atv.md.Remd(TEMPERATURES, dt, 1, 11, tau, units)
    driver.set_evaluator(atv.potentials.bond.Harmonic([1.0], [2.0]))
    return driver


def _dimer(delta=(1, 2, 2)):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([73, 11], dtype=np.int32))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint32))
    for axis, d in zip("xyz", delta, strict=True):
        atoms.insert(axis, np.array([4.0, 4.0 + d]))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


def _vectors(frame, prefix):
    return np.column_stack([frame["atoms"][prefix + axis] for axis in "xyz"])


def _check(actual, expected):
    error = np.abs(np.asarray(actual) - expected)
    assert np.all(error <= np.where(np.asarray(expected) == 0, 1e-10, 1e-8 * np.abs(expected))), (actual, expected)


@pytest.mark.parametrize("kind", ["T", "H"])
@pytest.mark.parametrize("delta", [(1, 2, 2), (3, 0, 0)])
def test_replica_frozen_spring(kind, delta):
    # Unit masses, kB=1. Equal geometries make every exchange certain.
    driver = _ladder(kind, 1e-20, 1.0)
    frame = _dimer(delta)
    assert driver.assignment == MAPS[0]
    with pytest.raises(IndexError):
        driver.replica(0)
    with pytest.raises(AttributeError):
        driver.assignment = []
    previous = {}
    for step, attempts in enumerate([2, 3, 5, 6], start=1):
        driver.run(frame, 1)
        labels = driver.assignment
        assert labels == MAPS[step]
        labels.clear()
        assert driver.assignment == MAPS[step]
        counts = (driver.exchange_attempts, driver.exchange_accepts)
        assert tuple(x() if kind == "H" else x for x in counts) == (attempts, attempts)
        for index in (-1, 4):
            with pytest.raises(IndexError):
                driver.replica(index)
        for slot, walker in enumerate(MAPS[step]):
            snapshot = driver.replica(slot)
            np.testing.assert_array_equal(snapshot["atoms"]["tag"], [73, 11])
            c = slot + 1 if kind == "H" else 1
            temperature = 1 if kind == "H" else TEMPERATURES[slot]
            force = 2 * c * np.array(delta) / 3
            _check(_vectors(snapshot, "f"), np.array([force, -force]))
            _check(snapshot.meta["energy"], c)
            _check(snapshot.meta["kinetic"], 1.5 * temperature)
            _check(snapshot.meta["thermostat_energy"], 0)
            _check(snapshot.meta["conserved"], c + 1.5 * temperature)
            v = _vectors(snapshot, "v")
            _check(v.sum(axis=0), 0)
            _check(np.sum(v * v) / 2, 1.5 * temperature)
            if step > 1:
                _check(v, previous[walker] * np.sqrt(temperature))
            previous[walker] = v / np.sqrt(temperature)
