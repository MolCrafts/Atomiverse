"""Hermitian QD-NEVPT2 on the two lowest LiH singlets."""

import gc

import numpy as np
import pytest
from test_hf_bindings import h2_frame, scf


def lih(distance):
    frame = h2_frame(distance)
    frame["atoms"]["atomic_number"] = np.array([3, 1], dtype=np.uint32)
    frame["atoms"]["mass"] = np.array([6.94, 1.008])
    return frame


def test_constructor_preserves_read_only_active_space_and_root_indices():
    method = scf.QDNEVPT2(scf.RHF("6-31G"), 4, 2, [0.6, 0.0, 0.4])
    assert (method.ncas, method.nelecas) == (4, 2)
    assert method.weights == [0.6, 0.0, 0.4]
    for field in ("ncas", "nelecas", "weights"):
        with pytest.raises(AttributeError):
            setattr(method, field, getattr(method, field))


def test_calc_energy_at_singlet_gap_minimum():
    # PySCF 2.15.1, neutral LiH along z, 2.78 Å (1.8897261245650618 bohr/Å).
    # RHF/STO-3G and SA-CASSCF(2,2), 1e-12 Ha, orbital gradient 1e-10,
    # dense direct_spin1 (ci0=None), AH tol 1e-24, lindep 1e-26, no natorb.
    # S² = 0, 2, 0. Hydrogen populations of roots 0 and 2 cross at 2.4–2.6 Å.
    # Gap minimum bracketed by 2.77 and 2.79 Å. mrpt.nevpt2 class inputs
    # (n,h,s) to _norm_to_energy with common canonical orbitals give b=1/(s+h/n).
    # Polarize n((C0+C2)/sqrt(2))-(n0+n2)/2 for G02, sum -G02*(b0+b2)/2.
    # Add Sijrs to both diagonals before diagonalizing. CI signs are arbitrary.
    rhf = scf.RHF("STO-3G", tol=1e-12)
    frame = lih(2.78)
    result = scf.QDNEVPT2(rhf, ncas=2, nelecas=2, weights=[0.5, 0.0, 0.5]).calc_energy(frame)
    assert isinstance(result, scf.QDNEVPT2Result)
    h = result.effective_hamiltonian
    np.testing.assert_array_equal(h, h.T)
    np.testing.assert_allclose(result.root_energies, [-7.743591799126804, -7.674020314266938], atol=1e-8, rtol=0)
    np.testing.assert_allclose(h.diagonal(), [-7.777109142197188, -7.704686382408209], atol=1e-8, rtol=0)
    np.testing.assert_allclose(abs(h[0, 1]), 0.000596324884696946, atol=1e-8, rtol=0)
    np.testing.assert_allclose(result.energies, [-7.777114051969519, -7.704681472635878], atol=1e-8, rtol=0)
    assert result.energies[0] < h[0, 0] - 1e-6
    np.testing.assert_allclose(frame.meta["energy"], rhf.energy() * 27.211386245988, atol=1e-8, rtol=0)


def test_calc_energy_single_state_with_external_space():
    # Same PySCF 2.15.1 settings at 1.6 Å, unweighted CASSCF.e_tot + NEVPT.kernel().
    method = scf.QDNEVPT2(scf.RHF("STO-3G", tol=1e-12), 2, 2, [1.0])
    gc.collect()
    result = method.calc_energy(lih(1.6))
    single = scf.NEVPT2(scf.RHF("STO-3G", tol=1e-12)).calc_energy(lih(1.6), 2, 2)
    np.testing.assert_allclose(result.energies, [-7.881789960896127], atol=1e-8, rtol=0)
    np.testing.assert_allclose(result.energies, [single.e_nevpt2], atol=1e-12, rtol=0)


def test_calc_energy_full_space_owns_read_only_results():
    method = scf.QDNEVPT2(scf.RHF("STO-3G"), 2, 2, [0.6, 0.4])
    first = method.calc_energy(h2_frame())
    roots = list(first.root_energies)
    assert method.calc_energy(h2_frame(1.2)).energies != roots
    np.testing.assert_array_equal(first.effective_hamiltonian, np.diag(roots))
    np.testing.assert_array_equal(first.energies, roots)
    for field in ("root_energies", "effective_hamiltonian", "energies"):
        with pytest.raises(AttributeError):
            setattr(first, field, getattr(first, field))


def test_calc_energy_one_determinant_uses_normalized_ground_vector():
    # H2 with one active orbital leaves a nonempty Srs class.
    rhf = scf.RHF("STO-3G", tol=1e-12)
    result = scf.QDNEVPT2(rhf, 1, 2, [1.0]).calc_energy(h2_frame())
    single = scf.NEVPT2(rhf).calc_energy(h2_frame(), 1, 2)
    assert single.e_corr < 0
    np.testing.assert_allclose(result.energies, [single.e_nevpt2], atol=1e-12, rtol=0)


@pytest.mark.parametrize("weights", [[], [0.9], [-0.1, 1.1], [np.nan], [np.inf]])
def test_constructor_rejects_invalid_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        scf.QDNEVPT2(scf.RHF("STO-3G"), 2, 2, weights)
