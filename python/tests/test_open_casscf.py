"""Single-root restricted CASSCF at nonzero spin projection."""

from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import diatomic_frame

REFERENCE = Path(__file__).resolve().parents[2] / "tests/data/reference"


def _transverse_axes(density, overlap):
    # Only the two transverse oxygen p functions can mix under axial rotation.
    np.testing.assert_allclose(overlap[2:4], np.eye(6)[2:4], atol=1e-12, rtol=0)
    occupations, axes = np.linalg.eigh(density[2:4, 2:4])
    assert occupations[1] - occupations[0] > 0.9
    rotation = np.eye(6)
    rotation[2:4, 2:4] = axes
    return rotation.T @ density @ rotation


# PySCF 2.15.1, cart=True, symmetry=False, neutral O at origin, partner on +z (Å).
# ROHF MINAO, DIIS(12,1), no damping, energy 1e-12 Ha, gradient 1e-8 Ha.
# Stable decreasing occupation order, CASSCF single root, canonicalization off,
# same tolerances, one microstep, AH start 1e-12, tol 1e-14, lindep 1e-24.
# CI tol 1e-13, residual 1e-11, lindep 1e-24. mc.e_tot and mc.make_rdm1().
# spin_square gives 0.75 for OH (4,3) and 2 for O2 (5,3).
@pytest.mark.parametrize(
    "case,distance,basis,alpha,beta,ncas,nelecas,core,energy",
    [
        ("oh", 0.9697, "STO-3G", 5, 4, 5, 7, 1, -74.3871217182725),
        ("o2", 1.2075, "6-31G", 9, 7, 6, 8, 4, -149.63664691876207),
    ],
)
def test_calc_energy_and_spin_summed_density(case, distance, basis, alpha, beta, ncas, nelecas, core, energy):
    frame = diatomic_frame(distance, element=8, mass=15.999)
    if case == "oh":
        frame["atoms"]["atomic_number"] = np.array([8, 1], dtype=np.uint32)
        frame["atoms"]["mass"] = np.array([15.999, 1.008])
    ref = atv.scf.ROHF(basis, alpha, beta)
    ref.set_init_guess("minao")
    ref.set_diis(12, 1)
    ref.set_damping(0)
    ref.set_convergence(1e-12, 1e-8)
    method = atv.scf.CASSCF(rhf=ref, ncas=ncas, nelecas=nelecas)
    method.set_max_iter(200)
    result = method.calc_energy(frame)
    assert result.converged and result.iterations > 1
    assert result.lowest_curvature is None
    assert result.orbital_gradient_norm < 1e-8
    assert (result.ncore, result.ncas, result.nelecas) == (core, ncas, nelecas)
    assert abs(result.e_casscf - energy) <= 1e-8
    assert result.root_energies == [result.e_casscf]
    assert abs(result.e_casscf - ref.energy() - result.e_corr) < 1e-12
    assert abs(frame.meta["energy"] - result.e_casscf * 27.211386245988) < 1e-8
    _, _, overlap = atv.scf.UHF(basis, alpha, beta).initial_density(frame, with_overlap=True)
    density = result.density
    expected = np.load(REFERENCE / f"open_casscf_{case}.npy")
    if case == "oh":
        # O 1s, 2s, 2px, 2py, 2pz, H 1s. UHF overlap and the reference
        # use unit-norm STO-3G contractions. ROHF uses the printed coefficients.
        # Norms from PySCF 2.15.1 gto.basis.load, gto_norm and gaussian_int.
        norms = [1.000000008273518, 1.000000013437669, *([1.0000000097606476] * 3), 0.9999999954448999]
        density *= np.outer(norms, norms)
        density = _transverse_axes(density, overlap)
        expected = _transverse_axes(expected, overlap)
    else:
        # Both codes order each oxygen as 1s, 2s, 3s, 2p(x,y,z), 3p(x,y,z).
        # Transform both AO indices to unit-norm contractions.
        norms = np.sqrt(np.diag(overlap))
        density *= np.outer(norms, norms)
        overlap = overlap / np.outer(norms, norms)
    assert abs(np.trace(density @ overlap) - alpha - beta) < 1e-9
    np.testing.assert_allclose(density, expected, atol=1e-6, rtol=0)


def test_open_shell_refuses_weights_and_forces():
    ref = atv.scf.ROHF("STO-3G", 9, 7)
    with pytest.raises(ValueError, match="weights require RHF"):
        atv.scf.CASSCF(ref, 6, 8, weights=[1.0])
    frame = diatomic_frame(1.2075, element=8, mass=15.999)
    with pytest.raises(ValueError, match="forces require RHF"):
        atv.scf.CASSCF(ref, 6, 8).calc_forces(frame)
    assert frame.meta["energy"] == -314.15


def test_open_shell_retries_after_exhausting_budget():
    frame = diatomic_frame(1.2075, element=8, mass=15.999)
    method = atv.scf.CASSCF(atv.scf.ROHF("STO-3G", 9, 7), 6, 8)
    method.set_max_iter(1)
    with pytest.raises(ValueError, match="macro iterations"):
        method.calc_energy(frame)
    assert frame.meta["energy"] == -314.15
    method.set_max_iter(200)
    first = method.calc_energy(frame)
    second = method.calc_energy(frame)
    assert first.converged and second.converged
    assert abs(first.e_casscf - second.e_casscf) < 1e-9
