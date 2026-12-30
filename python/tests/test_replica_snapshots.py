"""Python ownership, units and continuation of replica snapshots."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_MD", "ATV_BUILD_PATH")


def _ladder(kind, dt, tau, units="lj"):
    if kind == "H":
        return atv.path.HRemd(73, 11, 2, [2, 8], 1, dt, 1, 11, tau, units)
    driver = atv.md.Remd([1, 16], dt, 1, 11, tau, units)
    driver.set_evaluator(atv.potentials.bond.Harmonic([1.0], [2.0]))
    return driver


def _dimer():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([73, 11], dtype=np.int32))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint32))
    for axis, d in zip("xyz", (1, 2, 2), strict=True):
        atoms.insert(axis, np.array([4.0, 4.0 + d]))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        bonds.insert(key, np.array([value], dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


def _vectors(frame, prefix):
    return np.column_stack([frame["atoms"][prefix + axis] for axis in "xyz"])


@pytest.mark.parametrize("kind", ["T", "H"])
def test_replica_requires_populated_slot_and_returns_assignment_copy(kind):
    driver = _ladder(kind, 1e-20, 1.0)
    assert driver.assignment == [0, 1]
    with pytest.raises(IndexError):
        driver.replica(0)
    with pytest.raises(AttributeError):
        driver.assignment = []
    driver.run(_dimer(), 1)
    labels = driver.assignment
    assert labels == [1, 0]
    labels.clear()
    assert driver.assignment == [1, 0]
    for index in (-1, 2):
        with pytest.raises(IndexError):
            driver.replica(index)
    state = driver.replica(1)
    assert isinstance(state, molpy.Frame)
    np.testing.assert_array_equal(state["atoms"]["tag"], [73, 11])
    assert np.shape(state.meta["stress"]) == np.shape(state.meta["stress_kinetic"]) == (6,)


@pytest.mark.parametrize("kind", ["T", "H"])
def test_replica_survives_mutation_continuation_and_deletion(kind):
    frame = _dimer()
    driver = _ladder(kind, 0.001, 0.1)
    driver.run(frame, 1)
    held = driver.replica(1)
    energy = held.meta["energy"]
    original = _vectors(held, "")
    velocity = np.array(held["atoms"]["vx"], copy=True)
    edit = driver.replica(1)
    # Read again after the first repeat, then edit both copies.
    repeated = driver.replica(1)
    np.asarray(repeated["atoms"]["vx"])[:] = -42.0
    # A writable column view must be private to this read.
    np.asarray(edit["atoms"]["vx"])[:] = 42.0
    np.testing.assert_array_equal(driver.replica(1)["atoms"]["vx"], velocity)
    edit["atoms"]["x"] = np.zeros(2)
    edit["atoms"]["mass"] = np.zeros(2)
    edit["bonds"]["type_id"] = np.array([3], dtype=np.uint32)
    edit.meta["energy"] = 42.0
    fresh = driver.replica(1)
    np.testing.assert_array_equal(_vectors(fresh, ""), original)
    np.testing.assert_array_equal(fresh["atoms"]["mass"], [1, 1])
    np.testing.assert_array_equal(fresh["bonds"]["type_id"], [0])
    assert fresh.meta["energy"] == energy
    driver.run(frame, 1)
    assert driver.replica(1).meta["energy"] != energy
    assert driver.assignment == ([0, 1] if kind == "H" else [1, 0])
    if kind == "H":
        assert driver.exchange_attempts() == driver.exchange_accepts() == 2
    else:
        assert driver.exchange_attempts == driver.exchange_accepts == 1
    labels = driver.assignment
    frame["atoms"]["x"] = np.zeros(2)
    with pytest.raises(ValueError, match="unchanged"):
        driver.run(frame, 1)
    assert driver.assignment == labels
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
    state = driver.replica(1)
    assert state.meta["units_style"] == "si"
    c = 4 if kind == "H" else 1
    # Convert the frozen dimer result pinned in both C++ replica tests.
    np.testing.assert_allclose(state.meta["energy"], c * 1.602176634e-19, rtol=1e-8, atol=0)
    force = np.array([2.0, 4.0, 4.0]) * c / 3 * 1.602176634e-9
    np.testing.assert_allclose(_vectors(state, "f"), [force, -force], rtol=1e-8, atol=0)
    np.testing.assert_allclose(_vectors(state, ""), _vectors(frame, "") * 1e-10, rtol=1e-8, atol=0)


def test_temperature_new_frame_and_replacement_reset_walker_labels():
    driver = _ladder("T", 1e-20, 1.0)
    frame = _dimer()
    driver.run(frame, 3)
    assert driver.assignment == [0, 1]
    assert driver.exchange_attempts == 2
    driver.run(_dimer(), 1)
    assert driver.assignment == [1, 0]
    assert driver.exchange_attempts == 1
    driver.set_evaluator(atv.potentials.bond.Harmonic([2.0], [2.0]))
    assert driver.assignment == [0, 1]
    assert driver.exchange_attempts == 0
    with pytest.raises(IndexError):
        driver.replica(1)
