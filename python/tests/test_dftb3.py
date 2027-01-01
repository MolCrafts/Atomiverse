"""Molecular 3ob entry points and Frame publication."""

from pathlib import Path

import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
import molpy


def _molecule(numbers, xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    for axis, column in zip("xyz", np.array(xyz).T, strict=True):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame


@pytest.fixture
def water():
    return _molecule([8, 1, 1], [[0.0, 0.0, 0.0], [0.98, 0.02, -0.03], [-0.26, 0.96, 0.12]])


@pytest.mark.parametrize("periodic", [False, True])
def test_set_dispersion_preserves_charges_and_publishes_forces(water, periodic):
    se = atv.semiempirical
    boundary = se.DftbBoundary.lattice if periodic else se.DftbBoundary.cluster
    method = se.DFTB3(se.DftbSkSet.threeob, boundary)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    water.box = molpy.Box.cube(5.7)
    method.calc_energy(water)
    bare = water.meta["energy"]
    charges = water["atoms"]["charge"].copy()
    assert method.dispersion is None
    method.set_dispersion(se.DftbD3(periodic=periodic, three_body=True, cutoff=7.0))
    assert method.dispersion.three_body and method.neighbor_cutoff == 7.0
    with pytest.raises(ValueError, match="boundary"):
        method.set_dispersion(se.DftbD3(periodic=not periodic))
    forces = method.calc_forces(water)
    energy = water.meta["energy"]
    assert energy < bare
    assert forces.shape == (3, 3)
    np.testing.assert_array_equal(water["atoms"]["charge"], charges)
    method.calc_energy(water)
    assert water.meta["energy"] == pytest.approx(energy, abs=1e-10)
    for style, length in [("metal", 1.0), ("nano", 0.1)]:
        frame = atv.units.convert(water, style)
        driver = atv.Evaluate(units=style)
        driver.set_neighbor(atv.neighbor.NeighborList(method.neighbor_cutoff * length, 0.3 * length))
        driver.set_evaluator(method).run(frame)
        result = atv.units.convert(frame, "electronic")
        assert result.meta["energy"] == pytest.approx(energy, abs=1e-10, rel=0)
        np.testing.assert_allclose(
            np.column_stack([result["atoms"]["f" + a] for a in "xyz"]), forces, atol=1e-9, rtol=0
        )
    method.set_dispersion(None)
    method.calc_energy(water)
    assert water.meta["energy"] == bare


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


@pytest.mark.parametrize(
    "units, boundary",
    [("metal", atv.semiempirical.DftbBoundary.lattice), ("real", atv.semiempirical.DftbBoundary.cluster)],
)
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


def test_calc_energy_rejects_coincident_atoms_on_k_mesh():
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0]] * 2)
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.lattice)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    with pytest.raises(ValueError, match="coincident periodic atoms"):
        method.calc_energy(frame)


def test_hydrogen_damping_contract():
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    assert method.hydrogen_damping == 4.0
    with pytest.raises(AttributeError):
        method.hydrogen_damping = 3.5
    method.set_hydrogen_damping(3.5)
    for invalid in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and positive"):
            method.set_hydrogen_damping(invalid)
        assert method.hydrogen_damping == 3.5
    mio = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.mio)
    mio.set_hydrogen_damping(None)
    with pytest.raises(ValueError, match="ThreeOb"):
        mio.set_hydrogen_damping(4.0)
    assert mio.hydrogen_damping is None


# DFTB+ 26.1, neutral restricted 3ob-3-1, 0 K, ThirdOrderFull, no dispersion,
# DivideAndConquer, SCC tolerance 1e-10 e, 200 iterations. HCorrection=Damping
# (4, 3.5) or absent. Coordinates below in Å. get_energy * 27.211386245988,
# get_gross_charges, -get_gradients * 27.211386245988 * 1.8897261245650618.
# Dimer array axes: exponent, (H, O) Hubbard derivative pair in Ha, then
# [energy in eV, six charges in e, atom-major xyz forces in eV/Å].
@pytest.mark.parametrize("variant, dh, do", [(0, -0.1857, -0.1575), (1, -0.1657, -0.1575), (2, -0.1857, -0.1375)])
def test_damping_water_dimer(variant, dh, do):
    data = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/dftb3_damping.npy")
    frame = _molecule(
        [8, 1, 1, 8, 1, 1],
        [
            [0.0, 0.0, 0.0],
            [0.98, 0.02, -0.03],
            [-0.26, 0.96, 0.12],
            [2.85, 0.08, -0.06],
            [3.16, 0.82, 0.48],
            [3.20, -0.72, 0.32],
        ],
    )
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    du = list(atv.semiempirical.k3obHubbardDerivsHa)
    du[1], du[8] = dh, do
    method.set_hubbard_derivatives(du)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    for step, row in enumerate((0, 1, 2, 0)):
        if step:
            method.set_hydrogen_damping((4.0, 3.5, None)[row])
        expected = data[row, variant]
        forces = method.calc_forces(frame)
        np.testing.assert_allclose(frame.meta["energy"], expected[0], rtol=0, atol=1e-5)
        np.testing.assert_allclose(frame["atoms"]["charge"], expected[1:7], rtol=0, atol=1e-5)
        np.testing.assert_allclose(forces, expected[7:].reshape(6, 3), rtol=0, atol=1e-4)
        result = method.calc_energy(frame)
        np.testing.assert_allclose(result.energy_ha * 27.211386245988, expected[0], rtol=0, atol=1e-5)
        np.testing.assert_allclose(frame.meta["energy"], expected[0], rtol=0, atol=1e-5)


def test_damping_neutral_h2():
    # Same DFTB+ 26.1 settings as the dimer, 0.74 Å, dU_H = -0.1857 Ha.
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    method.set_hydrogen_damping(3.5)
    forces = method.calc_forces(frame)
    np.testing.assert_allclose(frame.meta["energy"], -18.246618609148758, atol=1e-5, rtol=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], [0.0, 0.0], atol=1e-5, rtol=0)
    fx = 0.10731694517048128
    np.testing.assert_allclose(forces, [[-fx, 0.0, 0.0], [fx, 0.0, 0.0]], atol=1e-4, rtol=0)
    method.calc_energy(frame)
    np.testing.assert_allclose(frame.meta["energy"], -18.246618609148758, atol=1e-5, rtol=0)


def test_damping_lattice_reuse(water):
    water.box = molpy.Box.cube(4.8)
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, atv.semiempirical.DftbBoundary.lattice)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    original = method.calc_forces(water).copy()
    for exponent in (3.5, None):
        method.set_hydrogen_damping(exponent)
        assert np.max(np.abs(method.calc_forces(water) - original)) > 1e-4
    method.set_hydrogen_damping(4.0)
    np.testing.assert_allclose(method.calc_forces(water), original, atol=1e-9, rtol=0)


@pytest.fixture
def mobile_water(water):
    water.meta["units_style"] = "metal"
    atoms = water["atoms"]
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    atoms.insert("mass", np.array([15.9994, 1.00794, 1.00794]))
    for axis in "xyz":
        atoms[axis] += 5.0
    return water


def _threeob():
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    method.set_convergence(1e-10)
    return method


def _check_snapshot(frame):
    # Compare the driver output with a standalone call at
    # the exported geometry. Keep the signs of all Cartesian components.
    copy = frame.copy()
    expected = _threeob().calc_forces(copy)
    assert frame.meta["energy"] == pytest.approx(copy.meta["energy"], rel=0, abs=1e-5)
    np.testing.assert_allclose(frame["atoms"]["charge"], copy["atoms"]["charge"], rtol=0, atol=1e-5)
    for i, axis in enumerate("xyz"):
        np.testing.assert_allclose(frame["atoms"]["f" + axis], expected[:, i], rtol=0, atol=1e-4)


@needs("ATV_BUILD_MD")
def test_verlet_continues_after_split_and_failed_setup(mobile_water):
    split = mobile_water.copy()
    method = _threeob()
    driver = atv.md.MD(units="metal")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(1e-4))  # ps
    driver.set_evaluator(method)
    method.set_max_iter(1)
    with pytest.raises(RuntimeError, match="SCC"):
        driver.run(split, 0)
    method.set_max_iter(200)
    for _ in range(2):
        driver.run(split, 2)
        _check_snapshot(split)
        assert method.last_scc_residual() <= method.tol

    full = atv.md.MD(units="metal")
    full.set_integrator(atv.md.integrator.VelocityVerlet(1e-4))
    full.set_evaluator(_threeob())
    full.run(mobile_water, 4)
    for key in ("x", "y", "z", "vx", "vy", "vz"):
        np.testing.assert_allclose(mobile_water["atoms"][key], split["atoms"][key], atol=1e-6, rtol=0)


@needs("ATV_BUILD_MINIMIZER")
def test_relaxation_exports_the_last_geometry(mobile_water):
    method = _threeob()
    method.calc_energy(mobile_water)
    initial = mobile_water.meta["energy"]
    driver = atv.minimizer.Minimize(units="metal")
    driver.set_optimizer(atv.minimizer.LBFGS(alpha0=0.01))
    driver.set_evaluator(method)
    assert driver.run(mobile_water, 1).iterations == 1
    assert mobile_water.meta["energy"] < initial
    _check_snapshot(mobile_water)


@needs("ATV_BUILD_PATH")
def test_neb_borrows_one_method_per_image(mobile_water):
    end = mobile_water.copy()
    end["atoms"]["x"][1] += 0.08
    band = atv.path.NEB(end, 3, 2.0)
    with pytest.raises(ValueError, match="distinct"):
        band.set_evaluator(_threeob())
    band.set_evaluator([_threeob() for _ in range(3)])
    assert band.run(mobile_water, 1) == 1
    for image in band.images:
        copy = image.copy()
        _threeob().calc_energy(copy)
        assert image.meta["energy"] == pytest.approx(copy.meta["energy"], abs=1e-5, rel=0)


@needs("ATV_BUILD_PATH")
@pytest.mark.parametrize("precharged", [False, True])
@pytest.mark.parametrize("prescribed", [False, True])
def test_neb_exports_dftb3_charges_per_image(mobile_water, precharged, prescribed):
    if precharged:
        _threeob().calc_energy(mobile_water)
    end = mobile_water.copy()
    end["atoms"]["x"][1] += 0.08
    middle = mobile_water.copy()
    middle["atoms"]["x"][1] += 0.03
    band = atv.path.NEB(end, [middle] if prescribed else 3, 2.0)
    methods = [_threeob() for _ in range(3)]
    band.set_evaluator(methods)
    band.run(mobile_water, 1)

    # The endpoints have zero projected forces but still have their own SCC charges.
    for image, method in zip(band.images, methods, strict=True):
        reference = image.copy()
        _threeob().calc_energy(reference)
        expected = reference["atoms"]["charge"]
        np.testing.assert_allclose(method.last_charges(), expected, atol=1e-5, rtol=0)
        assert "charge" in image["atoms"]
        np.testing.assert_allclose(image["atoms"]["charge"], expected, atol=1e-5, rtol=0)


@needs("ATV_BUILD_MC")
def test_rejected_translation_restores_electronic_state(mobile_water):
    method = _threeob()
    driver = atv.montecarlo.MC(1.0, seed=42, units="metal")
    driver.set_mover(atv.montecarlo.TranslateMove(0.4))
    driver.set_evaluator(method)
    before = mobile_water.copy()
    _threeob().calc_energy(before)
    driver.run(mobile_water, 1)
    assert driver.attempts() == 1 and driver.accepts() == 0
    for axis in "xyz":
        np.testing.assert_array_equal(mobile_water["atoms"][axis], before["atoms"][axis])
    assert driver.current_energy() == pytest.approx(before.meta["energy"], abs=1e-5, rel=0)
    assert method.last_energy() == pytest.approx(driver.current_energy(), abs=1e-5, rel=0)
    np.testing.assert_allclose(method.last_charges(), before["atoms"]["charge"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(mobile_water["atoms"]["charge"], before["atoms"]["charge"], rtol=0, atol=1e-5)


@needs("ATV_BUILD_VIB")
def test_hessian_uses_borrowed_method(mobile_water):
    method = _threeob()
    driver = atv.vibration.Hessian()
    driver.set_evaluator(method)
    result = driver.run(mobile_water)
    assert result.hessian.shape == (9, 9)
    assert len(result.frequencies) == 3
    assert 0 < method.last_scc_iterations() <= method.max_iter


@needs("ATV_BUILD_PATH")
def test_string_preserves_each_evaluated_charge_column(mobile_water):
    end = mobile_water.copy()
    end["atoms"]["x"][1] += 0.08
    path = atv.path.StringMethod(3, max_iter=1)
    path.set_evaluator(_threeob())
    path.run(mobile_water, end)
    for i in range(3):
        _check_snapshot(path.image(i))


@needs("ATV_BUILD_PATH")
def test_eigenvector_following_exports_charges_before_hessian_probes(mobile_water):
    search = atv.path.EigenvectorFollowing()
    search.set_evaluator(_threeob())
    search.run(mobile_water, 0)
    _check_snapshot(mobile_water)


@needs("ATV_BUILD_PATH")
def test_irc_retains_charges_for_each_bent_water(mobile_water):
    # Both signs of the bend lower the energy of linear water.
    atoms = mobile_water["atoms"]
    atoms["x"][:] = [5.0, 5.96, 4.04]
    atoms["y"][:] = atoms["z"][:] = 5.0
    path = atv.path.Irc(max_steps=1)
    path.set_evaluator(_threeob())
    path.run(mobile_water, np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]))
    for image in (path.forward_image, path.backward_image):
        _check_snapshot(image(0))
        _check_snapshot(image(1))


def test_molecular_charge_and_closed_shell_errors():
    se = atv.semiempirical
    hydroxide = _molecule([8, 1], [[0.0, 0.0, 0.0], [0.98, 0.02, -0.03]])
    method = se.DFTB3(se.DftbSkSet.threeob, charge=-1)
    assert method.charge == -1
    assert method.boundary == se.DftbBoundary.cluster
    assert method.hubbard_du_ha == se.k3obHubbardDerivsHa
    forces = method.calc_forces(hydroxide)
    assert forces.shape == (2, 3)
    assert np.isfinite(hydroxide.meta["energy"])
    np.testing.assert_array_equal(hydroxide["atoms"]["charge"], method.last_charges())
    with pytest.raises(ValueError, match="even electron count"):
        se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.cluster, charge=2).calc_energy(hydroxide)
    with pytest.raises(ValueError, match="ThreeOb cluster"):
        se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice, charge=-1)
    with pytest.raises(TypeError):
        se.DFTB3(se.DftbSkSet.threeob, charge=-0.5)


def test_third_order_choice(water):
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob)
    assert method.third_order == se.DftbThirdOrder.full
    method.set_third_order(se.DftbThirdOrder.diagonal)
    with pytest.raises(ValueError, match="set_hubbard_derivatives"):
        method.calc_forces(water)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    assert method.calc_forces(water).shape == (3, 3)
    assert method.third_order == se.DftbThirdOrder.diagonal
    assert method.hydrogen_damping == 4.0
    assert np.isfinite(method.last_e3())
    method.set_third_order(se.DftbThirdOrder.full)
    assert method.third_order == se.DftbThirdOrder.full
    with pytest.raises(ValueError, match="ThreeOb"):
        se.DFTB3(se.DftbSkSet.mio).set_third_order(se.DftbThirdOrder.diagonal)


def test_thermal_cluster():
    se = atv.semiempirical
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
    frame.meta["units_style"] = "real"
    method = se.DFTB3(se.DftbSkSet.threeob, electronic_temperature=300)
    assert method.electronic_temperature == 300
    assert method.calc_forces(frame).shape == (2, 3)
    assert method.last_occupations().shape == (2,)
    assert method.last_electron_count() == pytest.approx(method.last_occupations().sum())
    assert method.last_entropy() > 0
    assert method.last_internal_energy() > method.last_energy() == pytest.approx(frame.meta["energy"])
    with pytest.raises(ValueError, match="zero electronic temperature"):
        method.td_casida(frame, 1)
    cold = se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.cluster, electronic_temperature=0.0)
    cold.calc_energy(frame)
    assert cold.last_internal_energy() == cold.last_energy()
    for invalid in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="electronic_temperature"):
            se.DFTB3(se.DftbSkSet.threeob, electronic_temperature=invalid)
    with pytest.raises(ValueError, match="cluster"):
        se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.lattice, electronic_temperature=300)


def test_open_shell_threeob():
    se = atv.semiempirical
    frame = _molecule([8, 1], [[0.0, 0.0, 0.0], [0.98, 0.0, 0.0]])
    method = se.DFTB3(se.DftbSkSet.threeob, multiplicity=2)
    assert method.multiplicity == 2
    with pytest.raises(ValueError, match="set_spin"):
        method.calc_forces(frame)
    for resolved in (False, True):
        method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=resolved)
        assert method.shell_resolved_spin is resolved
        assert len(method.spin_w_ha) == len(se.kDftbSpinConstantsPbeHa)
        assert not method.last_mulliken_spin()
        force = method.calc_forces(frame)
        assert len(method.last_mulliken_spin()) == 2
        assert np.isfinite(method.last_e3())
        assert frame.meta["energy"] == method.last_energy()
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
        np.testing.assert_array_equal(np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]), force)
    with pytest.raises(ValueError, match="3ob cluster"):
        se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice, multiplicity=2)
