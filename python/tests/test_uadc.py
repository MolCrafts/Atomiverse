"""Spin-resolved vertical ionizations of canonical UHF references."""

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import scf
from test_scf import _make_frame

_WATER = [(0, 0, 0.1173), (0, 0.7572, -0.4692), (0, -0.7572, -0.4692)]
_OH = [(0, 0, 0), (0, 0, 0.970)]


# PySCF 2.15.1, geometries above in Å times 1.8897261245650618 in Bohr.
# Cartesian STO-3G, MINAO UHF, thresholds 1e-11 Ha and 1e-10, no fitting.
# mf.e_tot and UADC.kernel_gs e_corr [Ha]. Eigenvalues of the symmetric
# matrix of UADCIPCVS.gen_matvec on unit vectors, or ordinary UADCIP for
# None, times 27.211386245988. Residuals below 1e-9 Ha. Entries give the
# dimension and first six roots including satellites and spin multiplicity.
@pytest.mark.parametrize(
    "name, charge, beta, scf_ha, mp2_ha, spectra",
    [
        (
            "OH",
            0,
            4,
            -74.36266919476726,
            -0.015810842737513185,
            [
                (1, 36, [546.589340126, 547.347225611, 571.304728727, 572.079577214, 572.716300863, 574.708226011]),
                (4, 90, [8.999680620, 12.531839624, 13.266603981, 14.555606490, 29.742271010, 31.848227735]),
                (None, 91, [8.999680620, 10.330784284, 12.531839624, 13.266603981, 14.555606490, 29.742271010]),
            ],
        ),
        (
            "H2O+",
            1,
            4,
            -74.65589871362084,
            -0.02766532608122596,
            [
                (1, 59, [563.911106190, 564.705343735, 592.789457089, 593.630031384, 594.410231938, 595.692969443]),
                (4, 146, [25.840493761, 27.907669259, 31.071307415, 32.051221481, 46.639100598, 49.448222794]),
                (None, 147, [25.840493761, 27.393515901, 27.907669259, 31.071307415, 32.051221481, 46.639100598]),
            ],
        ),
        (
            "H2O",
            0,
            5,
            -74.96302313846289,
            -0.035545651648471885,
            [
                (5, 150, [8.277183499, 8.277183499, 10.773204989, 10.773204989, 16.445280690, 16.445280690]),
                (None, 150, [8.277183499, 8.277183499, 10.773204989, 10.773204989, 16.445280690, 16.445280690]),
            ],
        ),
    ],
)
def test_cvs_ip_adc2_spectrum(name, charge, beta, scf_ha, mp2_ha, spectra):
    xyz = _OH if name == "OH" else _WATER
    frame = _make_frame([8, 1, 1][: len(xyz)], [15.999, 1.008, 1.008][: len(xyz)], xyz)
    mf = atv.scf.UHF("STO-3G", 5, beta, charge=charge, tol=1e-11, max_iter=300)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-10)
    mf.calc_energy(frame)
    assert mf.converged()
    assert (mf.n_alpha, mf.n_beta) == (5, beta)
    assert mf.energy() == pytest.approx(scf_ha, abs=1e-11)
    before = frame.meta["energy"]
    solver = atv.scf.UADC(mf)
    del mf
    for core, dimension, expected in spectra:
        partial = solver.cvs_ip_adc2(core, 6)
        assert isinstance(partial, scf.IPADC2Result)
        assert partial.e_corr_mp2_ha == pytest.approx(mp2_ha, abs=1e-9)
        np.testing.assert_allclose(partial.energy_ev, expected, rtol=0, atol=1e-5)
        full = solver.cvs_ip_adc2(core, dimension)
        assert len(full.energy_ev) == dimension
        assert np.all(np.diff(full.energy_ev) >= 0)
        np.testing.assert_allclose(partial.energy_ev, full.energy_ev[:6], rtol=0, atol=1e-8)
        if core == 5:
            ordinary = solver.cvs_ip_adc2(None, dimension)
            np.testing.assert_allclose(full.energy_ev, ordinary.energy_ev, rtol=0, atol=1e-8)
        with pytest.raises(ValueError, match="n_states"):
            solver.cvs_ip_adc2(core, dimension + 1)
    assert before == frame.meta["energy"]


def test_cvs_ip_adc2_requires_current_reference_and_valid_counts():
    frame = _make_frame([8, 1, 1], [15.999, 1.008, 1.008], _WATER)
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=300)
    mf.set_init_guess("minao")
    solver = atv.scf.UADC(uhf=mf)
    mf.calc_energy(frame)
    assert atv.scf.UADC is atv.scf.UADC3
    assert len(atv.scf.UADC3(mf=mf).solve(1).energy_ev) == 1
    for core in (-1, 0, 5):
        with pytest.raises(ValueError, match="n_core"):
            solver.cvs_ip_adc2(core)
    with pytest.raises(ValueError, match="n_states"):
        solver.cvs_ip_adc2(1, 0)
    with pytest.raises(TypeError):
        solver.cvs_ip_adc2()
    mf.set_damping(0.2)
    with pytest.raises(RuntimeError, match="calc_energy"):
        solver.cvs_ip_adc2(1)
    mf.calc_energy(frame)
    assert len(solver.cvs_ip_adc2(1).energy_ev) == 1
    # Changing the Hamiltonian settings invalidates the reference without rewiring SCF stages.
    mf.set_ecp("def2-ECP")
    with pytest.raises(RuntimeError, match="calc_energy"):
        solver.cvs_ip_adc2(1)
    mf.set_ecp("")
    mf.calc_energy(frame)
    assert len(solver.cvs_ip_adc2(1).energy_ev) == 1
    failed = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=1)
    failed.calc_energy(frame)
    with pytest.raises(RuntimeError, match="calc_energy"):
        atv.scf.UADC(failed).cvs_ip_adc2(None)
