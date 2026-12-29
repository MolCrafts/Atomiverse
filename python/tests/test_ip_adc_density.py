"""IP-ADC(2) ionized states in the canonical spatial MO basis."""

import gc
from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import water_frame


def test_ip_adc2_density_water():
    # PySCF 2.15.1, neutral singlet water_frame in Angstrom, Cartesian STO-3G,
    # MINAO RHF (1e-11 Ha, gradient 1e-10), exact all-electron ADC(2), IP,
    # approx_trans_moments=False, compute_properties=False. RADCIP.gen_matvec
    # Davidson (1e-11 Ha, residual 1e-9), two lowest roots, make_rdm1(ao_repr=False).
    # Stack C, S, energies (row 0 orbitals, row 1 IPs in Ha), then the two densities.
    pin = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/ip_adc2_water.npy")
    frame = water_frame()
    rhf = atv.scf.RHF("STO-3G", max_iter=200)
    rhf.set_init_guess("minao")
    rhf.set_convergence(1e-11, 1e-10)
    rhf.calc_energy(frame)
    before = frame.meta["energy"]
    coords = np.array(frame["atoms"]["z"], copy=True)
    adc = atv.scf.ADC(rhf)
    del rhf
    gc.collect()
    result = adc.ip_adc2_density(n_states=2)
    assert isinstance(result, atv.scf.IPADC2DensityResult)
    np.testing.assert_allclose(result.spectrum.energy_ev, pin[2, 1, :2] * 27.211386245988, atol=1e-4, rtol=0)
    assert len(result.residual_norm_ha) == 2
    assert all(0 <= value <= 1e-9 for value in result.residual_norm_ha)
    # Both AO orders are O 1s, 2s, 2px, 2py, 2pz, H 1s, H 1s.
    # Isolated MOs here, so the overlap alone fixes permutations and phases.
    q = pin[0].T @ pin[1] @ result.mo_coeff
    for block in (q[:5, :5], q[5:, 5:]):
        indices = np.abs(block).argmax(axis=1)
        np.testing.assert_array_equal(np.sort(indices), np.arange(len(block)))
        np.testing.assert_allclose(abs(block[np.arange(len(block)), indices]), 1, atol=1e-7, rtol=0)
    dm = result.density_mo
    assert dm.shape == (2, 7, 7)
    np.testing.assert_allclose(q @ dm @ q.T, pin[3:], atol=1e-6, rtol=0)
    np.testing.assert_allclose(dm, dm.transpose(0, 2, 1), atol=1e-10, rtol=0)
    np.testing.assert_allclose(dm.trace(axis1=1, axis2=2), 9, atol=1e-10, rtol=0)
    assert frame.meta["energy"] == before
    np.testing.assert_array_equal(frame["atoms"]["z"], coords)
    assert not dm.flags["W"] and not result.mo_coeff.flags["W"]
    assert not np.shares_memory(dm, result.density_mo)
    del result, adc
    gc.collect()
    np.testing.assert_allclose(q @ dm @ q.T, pin[3:], atol=1e-6, rtol=0)


def test_ip_adc2_density_reference_and_counts():
    rhf = atv.scf.RHF("STO-3G")
    adc = atv.scf.ADC(rhf)
    with pytest.raises(RuntimeError, match="no SCF result"):
        adc.ip_adc2_density()
    rhf.calc_energy(water_frame())
    for count in (0, 6):
        with pytest.raises(ValueError, match="n_states"):
            adc.ip_adc2_density(count)
    result = adc.ip_adc2_density()
    assert result.density_mo.shape == (1, 7, 7)
    with pytest.raises(AttributeError):
        result.density_mo = None


def test_ip_adc2_density_rejects_unconverged_reference():
    rhf = atv.scf.RHF("STO-3G", max_iter=1)
    assert not rhf.calc_energy(water_frame()).converged
    with pytest.raises(RuntimeError, match=r"converged|no SCF result"):
        atv.scf.ADC(rhf).ip_adc2_density()
