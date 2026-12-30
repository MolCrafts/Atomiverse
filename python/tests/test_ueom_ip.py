"""Right vertical ionizations from the public UCCSD method."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")

import atomiverse as atv
from test_scf import _h2o_pyscf_frame, _make_frame


# PySCF 2.15.1, Cartesian STO-3G, symmetry off, Angstrom * 1.8897261245650618.
# MINAO UHF (1e-11 Ha, gradient 1e-8), unfrozen UCCSD (1e-12 Ha, 1e-10
# packed increment, DIIS 8). Outputs mf.e_tot, spin_square()[0], cc.e_tot,
# and the four lowest real eigenvalues of EOMIP.matvec on unit vectors
# (beta, alpha, alpha, alpha removal), times 27.211386245988 eV/Ha.
@pytest.mark.parametrize(
    "charge,uhf,s2,ccsd,roots",
    [
        (
            0,
            -74.36263327684213,
            0.7532550326868228,
            -74.38712682144448,
            [8.927143603882337, 9.510549144754025, 12.10974167589202, 12.533943674395037],
        ),
        (
            1,
            -74.65589871362084,
            0.7552020403737476,
            -74.69482492959142,
            [26.03698883381602, 26.78030323705226, 27.941140127311147, 30.33003670589036],
        ),
    ],
)
def test_vertical_removal(charge, uhf, s2, ccsd, roots):
    # H2O+ O(0,0,.1173), H(0,+/-.7572,-.4692), or neutral OH.
    frame = (
        _h2o_pyscf_frame() if charge else _make_frame([8, 1], [15.999, 1.008], [(0.0, 0.0, 0.0), (0.0, 0.0, 0.96966)])
    )
    if charge:
        frame.meta["units_style"] = "real"
    mf = atv.scf.UHF("STO-3G", 5, 4, charge=charge, tol=1e-11, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, residual=1e-8)
    method = atv.scf.UCCSD(mf)
    method.set_diis(8)
    method.set_convergence(1e-10)
    method.set_max_iter(200)
    result = method.eom_ip_ccsd(frame, n_states=4)
    assert isinstance(result, atv.scf.EOMIPCCSDResult)
    assert result.converged and 0 < result.ccsd_iterations <= 200
    assert method.residual_l2 < 1e-10
    assert mf.energy() == pytest.approx(uhf, abs=1e-8)
    assert mf.spin_square() == pytest.approx(s2, abs=1e-7)
    assert result.e_ccsd_ha == pytest.approx(ccsd, abs=1e-8)
    assert result.e_corr_ha == pytest.approx(ccsd - uhf, abs=1e-8)
    np.testing.assert_allclose(result.energy_ev, roots, atol=1e-5, rtol=0)
    assert len(result.residual_norm_ha) == 4
    assert all(0 <= r < 1e-9 for r in result.residual_norm_ha)
    factor = 23.060547830619 if charge else 1.0
    assert frame.meta["energy"] == pytest.approx(ccsd * 27.211386245988 * factor, abs=1e-5)


def test_spin_multiplicity():
    # A singlet H2 parent has degenerate alpha and beta removal partners.
    frame = _make_frame([1, 1], [1.008, 1.008], [(0.0, 0.0, 0.0), (0.0, 0.0, 0.74)])
    method = atv.scf.UCCSD(atv.scf.UHF("STO-3G", 1, 1))
    result = method.eom_ip_ccsd(frame, 2)
    assert len(result.energy_ev) == 2
    assert result.energy_ev[0] == pytest.approx(result.energy_ev[1], abs=1e-9)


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
