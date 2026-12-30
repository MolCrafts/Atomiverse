"""Periodic finite displacements of diamond silicon with a borrowed PW evaluator."""

import gc
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_VIB", "ATV_BUILD_PW")

import atomiverse as atv

DATA = Path(__file__).resolve().parents[2] / "tests/data"
# Quantum ESPRESSO 7.6 pw.x, separate from-scratch SCFs at +h, -h for each
# atom/axis of silicon(2) below. Si_lda_nc.upf, PZ, 20/80 Ry, Γ, 64x32x32
# hard and smooth grids, 8 doubly occupied bands, nosym/noinv, Davidson,
# mixing_beta=0.5, conv_thr=1e-16 Ry. XML output/forces [Ha/Bohr] multiplied
# by 27.211386245988 * 1.8897261245650618. Rows 24:36 are (K+K.T)/2 with
# K = -(F+ - F-)/(2h). Row 36 is eigh of that matrix divided by 28.085 u.
# The primitive-cell pin uses 4 bands, a 32³ grid and the same settings.
# Its 12 force rows precede the 6 IFC rows and the eigenvalues. The tighter
# energy threshold is needed because 1e-12 Ry changed forces by >7e-6 eV/Å.
REFERENCE = np.load(DATA / "reference/phonon_pw_si4.npy")
STEP = 0.001
MASS = 28.085
# CODATA 2014, sqrt(eV / (Å² u)) to cm⁻¹.
CM = np.sqrt(1.6021766208e-19 * 1e20 * 6.022140857e26) / (2 * np.pi * 29979245800)


def silicon(repeats=1):
    a = 5.43
    cell = (np.ones((3, 3)) - np.eye(3)) * (a / 2)
    basis = np.array([[0, 0, 0], [a / 4] * 3])
    xyz = np.vstack([basis + i * cell[:, 0] for i in range(repeats)])
    cell[:, 0] *= repeats
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.meta["energy"] = 17.0
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
    atoms = molpy.Block()
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values.copy())
        atoms.insert("f" + axis, np.full(len(xyz), 3.0))
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("atomic_number", np.full(len(xyz), 14, dtype=np.uint32))
    atoms.insert("pw_species", np.tile(np.array([1, 0], dtype=np.uint64), repeats))
    atoms.insert("mass", np.full(len(xyz), MASS))
    frame["atoms"] = atoms
    return frame


def pw(repeats, max_iter=200):
    # Two slots of the same element require the replicated pw_species column.
    si = atv.pw.UpfPseudopotential(str(DATA / "pw/Si_lda_nc.upf"))
    method = atv.pw.PW(potentials=[si, si], ecut_ry=20, ecutrho_ry=80, xc="PZ81")
    method.set_grid([32 * repeats, 32, 32])
    method.set_mixing(0.5)
    method.set_convergence(1e-12)
    method.set_max_iter(max_iter)
    return method


def check_input(frame):
    original = silicon()
    for name in ("x", "y", "z", "fx", "fy", "fz", "atomic_number", "pw_species", "tag", "mass"):
        np.testing.assert_array_equal(frame["atoms"][name], original["atoms"][name])
    np.testing.assert_array_equal(frame.box.matrix, original.box.matrix)
    assert frame.meta["energy"] == 17.0
    assert frame.meta["units_style"] == "metal"


@pytest.mark.parametrize("index", range(24))
def test_displaced_forces(index):
    frame = silicon(2)
    atom, axis = divmod(index // 2, 3)
    frame["atoms"]["xyz"[axis]][atom] += STEP if index % 2 == 0 else -STEP
    forces = pw(2).calc_forces(frame)
    np.testing.assert_allclose(np.ravel(forces), REFERENCE[index], rtol=0, atol=1e-6)


def check_spectrum(repeats, reference):
    frame = silicon()
    driver = atv.vibration.Phonon(repeats, 1, 1)
    driver.set_evaluator(pw(repeats))
    gc.collect()
    result = driver.run(frame)
    check_input(frame)
    assert (result.n_unit, result.n_atoms, result.na, result.nb, result.nc) == (2, 2 * repeats, repeats, 1, 1)
    check_modes(result, reference)


def check_modes(result, reference):
    dim = 3 * result.n_atoms
    assert result.frequency_units == "cm^-1"
    assert result.hessian_units == "eV/Angstrom^2"
    hessian, modes, freq = result.hessian, result.normal_modes, result.frequencies
    assert hessian.shape == modes.shape == (dim, dim)
    assert freq.shape == (dim,)
    np.testing.assert_array_equal(hessian, hessian.T)
    np.testing.assert_allclose(hessian, reference[2 * dim : 3 * dim], rtol=0, atol=1e-3)
    values = freq * np.abs(freq) / CM**2
    assert np.all(np.diff(freq) >= 0)
    np.testing.assert_allclose(modes.T @ modes, np.eye(dim), rtol=0, atol=1e-12)
    np.testing.assert_allclose(hessian @ modes / MASS, modes * values, rtol=0, atol=1e-12)
    # Centered differences amplify force errors by 1/h. Weyl bounds
    # eigenvalue errors by the largest possible absolute row sum.
    bound = dim * 1e-3 / MASS
    expected = reference[3 * dim]
    np.testing.assert_allclose(values, expected, rtol=0, atol=bound)
    zero = np.abs(expected) <= bound
    assert zero.sum() == 3
    assert np.all(np.abs(values[zero]) <= bound)
    stable = expected > bound
    assert np.all(freq[stable] >= CM * np.sqrt(expected[stable] - bound))
    assert np.all(freq[stable] <= CM * np.sqrt(expected[stable] + bound))
    assert np.all(freq[expected < -bound] < 0)


def test_unit_cell_spectrum():
    check_spectrum(1, np.load(DATA / "reference/phonon_pw_si2.npy"))


def test_two_image_spectrum():
    # Quantum ESPRESSO 7.6 pw.x, same settings and XML reduction as the
    # primitive Si2 pin above, with the orthorhombic cell doubled along x.
    # The unequal edges separate the three modes folded from the zone edge.
    unit = molpy.Frame()
    unit.meta["units_style"] = "metal"
    unit.box = molpy.Box(molpy.core.Cell.matrix(np.diag([2.45, 2.8, 3.2]).tolist()))
    atoms = molpy.Block()
    for axis in "xyz":
        atoms.insert(axis, np.zeros(1))
    atoms.insert("atomic_number", np.array([14], dtype=np.uint32))
    atoms.insert("mass", np.array([MASS]))
    atoms.insert("pw_species", np.array([1], dtype=np.uint64))
    unit["atoms"] = atoms
    driver = atv.vibration.Phonon(2, 1, 1)
    driver.set_evaluator(pw(1))  # 32³ grid on the expanded cell
    result = driver.run(unit)
    assert (result.n_unit, result.n_atoms, result.na, result.nb, result.nc) == (1, 2, 2, 1, 1)
    check_modes(result, np.load(DATA / "reference/phonon_pw_si2_orthorhombic.npy"))


def test_repeated_unit_cell():
    frame = silicon()
    driver = atv.vibration.Phonon()
    driver.set_evaluator(pw(1))
    first = driver.run(frame)
    check_input(frame)
    assert first.hessian.shape == (6, 6)
    with pytest.raises(RuntimeError, match="before the first run"):
        driver.set_evaluator(pw(1))
    np.testing.assert_allclose(driver.run(frame).hessian, first.hessian, rtol=0, atol=1e-10)
    check_input(frame)


@pytest.mark.parametrize("repeats", [1, 2])
def test_unconverged_displacement(repeats):
    frame = silicon()
    driver = atv.vibration.Phonon(repeats, 1, 1)
    driver.set_evaluator(pw(repeats, max_iter=1))
    with pytest.raises(RuntimeError, match="SCF did not converge"):
        driver.run(frame)
    check_input(frame)
