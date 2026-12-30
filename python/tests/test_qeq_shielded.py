"""Neutral shielded charges by atom tag, at rest and during MD."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (wheel 2025.7.22.4.0). Metal, periodic 32 Å cube,
# atom_style charge, pair_style zero 10, neighbor 2 bin. Types 1,2,2 below.
# fix eq all qeq/reaxff 1 0 10 1e-12 params maxiter 500
# gather_atoms("q", 1, 1) after run 0, then set atom 3 x 16.24 and run 0.
PARAMS = [(1, 8.5000, 17.9978, 1.0503), (2, 5.3200, 14.8732, 1.0206)]
XYZ = np.array([[16.05, 16.02, 16.11], [16.03, 16.80, 15.53], [15.94, 15.28, 15.49]])
INITIAL = np.array([-0.5117842036688979, 0.2557478619985834, 0.2560363416703144])
MOVED = np.array([-0.5078468714995208, 0.2568583499857721, 0.2509885215137487])


@pytest.fixture
def water():
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(32)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for axis, column in zip("xyz", XYZ.T, strict=True):
        atoms.insert(axis, column.copy())
        atoms.insert("v" + axis, np.array([0.0, 0.0, 3.0 if axis == "x" else 0.0]))
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    atoms.insert("type_id", np.array([1, 2, 2], dtype=np.uint64))
    atoms.insert("charge", np.ones(3))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
    frame["atoms"] = atoms
    return frame


@pytest.fixture
def model():
    qeq = atv.md.QEq(10.0)
    for params in PARAMS:
        qeq.set_type(*params)
    return qeq


def check(frame, reference):
    atoms = frame["atoms"]
    q = np.asarray(atoms["charge"])
    np.testing.assert_allclose(q, reference[np.asarray(atoms["tag"]) - 1], rtol=1e-8, atol=0.0)
    assert abs(q.sum()) < 1e-12


def test_run_replaces_only_charge_in_tagged_rows(water, model):
    keys = set(water["atoms"].keys())
    model.run(water, units="metal")
    check(water, INITIAL)
    assert set(water["atoms"].keys()) == keys
    np.testing.assert_allclose(model.charges, INITIAL, rtol=1e-8, atol=0.0)
    water["atoms"]["x"] = np.array([16.05, 16.03, 16.24])
    for key in keys:
        water["atoms"][key] = np.asarray(water["atoms"][key])[[2, 0, 1]]
    atv.Evaluate(units="metal").set_evaluator(model).run(water)
    check(water, MOVED)
    np.testing.assert_allclose(model.charges, MOVED[[2, 0, 1]], rtol=1e-8, atol=0.0)


def test_run_converts_shielding_and_restores_charge(water):
    si = atv.md.QEq(1e-9)
    for kind, chi, eta, gamma in PARAMS:
        si.set_type(kind, chi, eta / 1.602176634e-19, gamma=gamma * 1e10)
    si.run(water, units="si")
    check(water, INITIAL)
    np.testing.assert_allclose(si.charges, INITIAL * 1.602176634e-19, rtol=1e-8, atol=0.0)


def test_run_identical_types_are_neutral(water, model):
    water["atoms"]["type_id"] = np.full(3, 2, dtype=np.uint64)
    model.run(water, units="metal")
    # Equal chi makes q=0 stationary under the neutrality constraint.
    np.testing.assert_allclose(water["atoms"]["charge"], 0.0, atol=1e-12, rtol=0.0)


@pytest.fixture
def driver():
    return (
        atv.md.MD(units="metal")
        .set_integrator(atv.md.integrator.VelocityVerlet(0.025))
        .set_neighbor(atv.neighbor.NeighborList(10.0, 2.0))
        .set_evaluator(atv.md.FixGravity(0, 0, 0, 1))
    )


def test_set_observer_keeps_solver_alive_and_updates_each_step(water, driver):
    qeq = atv.md.QEq(10.0)
    for params in PARAMS:
        qeq.set_type(*params)
    driver.set_observer(qeq)
    del qeq
    gc.collect()
    driver.run(water, 0)
    check(water, INITIAL)
    driver.run(water, 2)
    driver.run(water, 2)
    check(water, MOVED)


def test_set_type_refreshes_initial_md_charges(water, driver, model):
    driver.set_observer(model)
    driver.run(water, 0)
    check(water, INITIAL)
    with pytest.raises(RuntimeError, match="separate model"):
        model.run(water, units="metal")
    model.set_type(1, *PARAMS[1][1:])
    driver.run(water, 0)
    np.testing.assert_allclose(water["atoms"]["charge"], 0.0, atol=1e-12, rtol=0.0)


def test_set_observer_rejects_multiple_charge_writers(driver, model):
    driver.set_observer(model)
    with pytest.raises(ValueError, match="already has"):
        driver.set_observer(atv.md.QEq(10.0))
    with pytest.raises(ValueError, match="already has"):
        driver.set_observer(atv.md.ConstPotBO(1))
    with pytest.raises(ValueError, match="already attached"):
        atv.md.MD(units="metal").set_observer(model)
