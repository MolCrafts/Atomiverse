"""IP-ADC(2) ionized states in the canonical spatial MO basis."""

import gc

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import water_frame


def test_ip_adc2_density_water():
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
    assert len(result.spectrum.energy_ev) == 2
    # First ionization in eV, pinned in IpAdc.IpAdcSpectrumMatchesWaterDensitiesAndIonizations.
    assert result.spectrum.energy_ev[0] == pytest.approx(8.27718349883444, abs=1e-4)
    assert len(result.residual_norm_ha) == 2
    assert result.mo_coeff.shape == (7, 7)
    dm = result.density_mo
    assert dm.shape == (2, 7, 7)
    assert frame.meta["energy"] == before
    np.testing.assert_array_equal(frame["atoms"]["z"], coords)
    assert not dm.flags["W"] and not result.mo_coeff.flags["W"]
    assert not np.shares_memory(dm, result.density_mo)
    entry = dm[0, 0, 0]
    del result, adc
    gc.collect()
    assert dm[0, 0, 0] == entry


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
