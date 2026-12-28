"""Molecular 3ob entry points and Frame publication."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
import molpy


@pytest.fixture
def water():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("x", np.array([0.0, 0.98, -0.26]))
    atoms.insert("y", np.array([0.0, 0.02, 0.96]))
    atoms.insert("z", np.array([0.0, -0.03, 0.12]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame


def test_run_requires_explicit_derivatives(water):
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    with pytest.raises(ValueError, match="set_hubbard_derivatives"):
        method.calc_energy(water)


def test_forces_overwrite_and_run_preserves_force_columns(water):
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    method.set_mixing(0.65)
    force = method.calc_forces(water)
    assert force.shape == (3, 3)
    assert np.linalg.norm(force) > 0.1
    assert water["atoms"]["charge"][0] < 0
    energy = water.meta["energy"]
    np.testing.assert_allclose(method.calc_forces(water), force, atol=1e-9)
    method.calc_energy(water)
    assert water.meta["energy"] == pytest.approx(energy, abs=1e-10)
    assert 0 < method.last_scc_iterations() <= method.max_iter
    assert method.last_scc_residual() < method.tol
    for i, axis in enumerate("xyz"):
        np.testing.assert_allclose(water["atoms"]["f" + axis], force[:, i], atol=1e-7)


@pytest.mark.parametrize("units", ["metal", "real"])
@pytest.mark.parametrize("boundary", [atv.semiempirical.DftbBoundary.cluster, atv.semiempirical.DftbBoundary.lattice])
def test_evaluate_publishes_energy_charges_and_forces_for_six_waters(water, units, boundary):
    atoms = molpy.Block()
    for key in ("atomic_number", "x", "y", "z"):
        values = np.tile(water["atoms"][key], 6)
        if key == "x":
            values += np.repeat(np.arange(6) * 5.0, 3)
        atoms.insert(key, values)
    frame = molpy.Frame()
    frame.meta["units_style"] = units
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, boundary)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    atv.Evaluate(units=units).set_evaluator(method).run(frame)
    energy = frame.meta["energy"]
    charges = np.array(frame["atoms"]["charge"])
    forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    expected = method.calc_forces(frame)
    assert energy == pytest.approx(frame.meta["energy"], abs=1e-10)
    np.testing.assert_allclose(charges, frame["atoms"]["charge"], atol=1e-10)
    np.testing.assert_allclose(forces, expected, atol=1e-9)


def test_constructor_selects_boundary():
    assert (
        atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob).boundary == atv.semiempirical.DftbBoundary.cluster
    )
    assert atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.mio).boundary == atv.semiempirical.DftbBoundary.lattice
    with pytest.raises(ValueError, match="boundary"):
        atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)


def test_run_rejects_coincident_images(water):
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, atv.semiempirical.DftbBoundary.lattice)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    water.box = molpy.Box(molpy.core.Cell.matrix([[0.98, 0, 0], [0.02, 8, 0], [-0.03, 0, 8]]))
    with pytest.raises(ValueError, match="coincident"):
        method.calc_energy(water)
