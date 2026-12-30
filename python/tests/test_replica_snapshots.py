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


def _spring(x, c):
    # U = c (r - 2)^2, F_A = 2 c (r - 2) (x_B - x_A)/r.
    d = x[1] - x[0]
    r = np.linalg.norm(d)
    a = 2 * c * (r - 2) * d / r
    return c * (r - 2) ** 2, np.array([a, -a])


@pytest.mark.parametrize("kind", ["T", "H"])
def test_replica_verlet_and_slot_virial(kind):
    # One unit-mass Verlet drift per round. exp(-dt/tau) rounds to one.
    dt = 0.001
    driver = _ladder(kind, dt, 1e20)
    frame = _dimer()
    x0 = _vectors(frame, "")
    voigt = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])
    previous = []
    for step in range(1, 5):
        driver.run(frame, 1)
        assert driver.assignment == MAPS[step]
        current = []
        for slot, walker in enumerate(MAPS[step]):
            donor = MAPS[step - 1].index(walker)
            c = donor + 1 if kind == "H" else 1
            scale = 1 if kind == "H" else np.sqrt(TEMPERATURES[slot] / TEMPERATURES[donor])
            state = driver.replica(slot)
            x = _vectors(state, "")
            v = _vectors(state, "v")
            if previous:
                start, velocity = previous[donor]
                _check(x, start + dt * (velocity + dt * _spring(start, c)[1] / 2))
            else:
                start = x0
            _check(v, ((x - start) / dt + dt * _spring(x, c)[1] / 2) * scale)
            energy, force = _spring(x, slot + 1 if kind == "H" else 1)
            _check(_vectors(state, "f"), force)
            _check(state.meta["energy"], energy)
            _check(state.meta["stress"], np.outer(x[0] - x[1], force[0])[voigt])
            kinetic = np.sum(v * v) / 2
            _check(state.meta["kinetic"], kinetic)
            _check(state.meta["stress_kinetic"], (v.T @ v)[voigt])
            _check(state.meta["thermostat_energy"], 0)
            _check(state.meta["conserved"], energy + kinetic)
            current.append((x, v))
        previous = current


@pytest.mark.parametrize("kind", ["T", "H"])
def test_replica_survives_mutation_continuation_and_deletion(kind):
    frame = _dimer()
    driver = _ladder(kind, 0.001, 0.1)
    driver.run(frame, 1)
    held = driver.replica(2)
    energy = held.meta["energy"]
    original = _vectors(held, "")
    velocity = np.array(held["atoms"]["vx"], copy=True)
    edit = driver.replica(2)
    # Read again after the first repeat, then edit both copies.
    repeated = driver.replica(2)
    np.asarray(repeated["atoms"]["vx"])[:] = -42.0
    # A writable column view must be private to this read.
    np.asarray(edit["atoms"]["vx"])[:] = 42.0
    np.testing.assert_array_equal(driver.replica(2)["atoms"]["vx"], velocity)
    edit["atoms"]["x"] = np.zeros(2)
    edit["atoms"]["mass"] = np.zeros(2)
    edit["bonds"]["type_id"] = np.array([3], dtype=np.uint32)
    edit.meta["energy"] = 42.0
    fresh = driver.replica(2)
    np.testing.assert_array_equal(_vectors(fresh, ""), original)
    np.testing.assert_array_equal(fresh["atoms"]["mass"], [1, 1])
    np.testing.assert_array_equal(fresh["bonds"]["type_id"], [0])
    assert fresh.meta["energy"] == energy
    driver.run(frame, 2)
    driver.run(frame, 1)
    other = _ladder(kind, 0.001, 0.1)
    other.run(_dimer(), 4)
    assert driver.assignment == other.assignment
    for name in ("exchange_attempts", "exchange_accepts"):
        left, right = getattr(driver, name), getattr(other, name)
        assert (left() == right()) if kind == "H" else (left == right)
    for slot in range(4):
        a, b = driver.replica(slot), other.replica(slot)
        for prefix in ("", "v", "f"):
            np.testing.assert_array_equal(_vectors(a, prefix), _vectors(b, prefix))
        for key in ("energy", "kinetic", "thermostat_energy", "conserved", "stress", "stress_kinetic"):
            np.testing.assert_array_equal(a.meta[key], b.meta[key])
    frame["atoms"]["x"] = np.zeros(2)
    with pytest.raises(ValueError, match="unchanged"):
        driver.run(frame, 1)
    assert driver.assignment == other.assignment
    del driver, frame
    np.testing.assert_array_equal(_vectors(held, ""), original)
    assert held.meta["energy"] == energy


@pytest.mark.parametrize("kind", ["T", "H"])
def test_replica_in_caller_units(kind):
    frame = _dimer()
    frame.meta["units_style"] = "metal"
    driver = _ladder(kind, 1e-20, 1.0, "metal")
    source = atv.units.convert(frame, "si")
    driver.run(source, 1)
    driver.run(source, 1)
    state = driver.replica(3)
    assert state.meta["units_style"] == "si"
    c = 4 if kind == "H" else 1
    # 1 eV = 1.602176634e-19 J, 1 angstrom = 1e-10 m.
    _check(state.meta["energy"], c * 1.602176634e-19)
    force = np.array([2.0, 4.0, 4.0]) * c / 3 * 1.602176634e-9
    _check(_vectors(state, "f"), np.array([force, -force]))
    _check(_vectors(state, ""), _vectors(frame, "") * 1e-10)


def test_temperature_new_frame_and_replacement_reset_walker_labels():
    driver = _ladder("T", 1e-20, 1.0)
    frame = _dimer()
    driver.run(frame, 2)
    assert driver.assignment == MAPS[2]
    driver.run(_dimer(), 1)
    assert driver.assignment == MAPS[1]
    assert driver.exchange_attempts == 2
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.0], [2.0]))
    assert driver.assignment == MAPS[0]
    assert driver.exchange_attempts == 0
    with pytest.raises(IndexError):
        driver.replica(1)
