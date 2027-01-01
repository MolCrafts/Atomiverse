"""Molecular 3ob entry points and Frame publication."""

from pathlib import Path

import numpy as np
import pytest
from _domains import skip_module_unless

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
