"""Right vertical ionizations from the public UCCSD method."""

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")

import atomiverse as atv
from test_scf import _h2o_pyscf_frame, _make_frame


def test_vertical_removal():
    # Singlet H2 has degenerate alpha and beta removal partners.
    frame = _make_frame([1, 1], [1.008, 1.008], [(0.0, 0.0, 0.0), (0.0, 0.0, 0.74)])
    frame.meta["units_style"] = "real"
    mf = atv.scf.UHF("STO-3G", 1, 1, tol=1e-11, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, residual=1e-8)
    method = atv.scf.UCCSD(mf)
    method.set_diis(8)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    result = method.eom_ip_ccsd(frame, n_states=2)
    assert isinstance(result, atv.scf.EOMIPCCSDResult)
    assert result.converged and 0 < result.ccsd_iterations <= 200
    assert method.residual_l2 < 1e-10
    assert len(result.energy_ev) == len(result.residual_norm_ha) == 2
    assert all(0 <= r < 1e-9 for r in result.residual_norm_ha)
    assert result.energy_ev[0] == pytest.approx(16.30175337833005, abs=1e-5)
    assert result.energy_ev[0] == pytest.approx(result.energy_ev[1], abs=1e-9)
    assert result.e_corr_ha == pytest.approx(result.e_ccsd_ha - mf.energy(), abs=1e-8)
    assert frame.meta["energy"] == pytest.approx(result.e_ccsd_ha * 27.211386245988 * 23.060547830619, abs=1e-5)


@pytest.mark.parametrize(
    "states,scf_cap,cc_cap,message",
    [
        (0, 200, 200, "positive counts"),
        (-1, 200, 200, "positive counts"),
        (148, 200, 1, "root count"),
        (1, 1, 200, "did not converge"),
        (1, 200, 1, "amplitudes did not converge"),
    ],
)
def test_failed_removal_preserves_energy(states, scf_cap, cc_cap, message):
    frame = _h2o_pyscf_frame()
    frame.meta["energy"] = 42.0
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=scf_cap)
    mf.set_init_guess("minao")
    method = atv.scf.UCCSD(mf)
    method.set_max_iter(cc_cap)
    with pytest.raises(ValueError, match=message):
        method.eom_ip_ccsd(frame, states)
    assert frame.meta["energy"] == 42.0
