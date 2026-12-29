"""Signed UCCSD attachment energies from the public Frame call."""

import atomiverse as atv
import pytest
from test_hf_bindings import h2_frame
from test_scf import _h2o_pyscf_frame, _make_frame


def _oh():
    return _make_frame([8, 1], [15.999, 1.008], [(0, 0, 0), (0, 0, 0.96966)])


def _h7():
    xyz = [(0, 0, (i // 2) * 2.24 + (i % 2) * 0.74) for i in range(7)]
    return _make_frame([1] * 7, [1.008] * 7, xyz)


# PySCF 2.15.1, angstrom, spherical STO-3G, MINAO, exact ERIs.
# UHF 1e-11/1e-8, all-electron UCCSD 1e-12/1e-10, DIIS 8. UHF and
# UCCSD e_tot [Ha], then the lowest real EOMEA.kernel roots [eV]
# seeded by diagonalizing EOMEA.matvec (residual < 1e-9 Ha).
# OH along z and H2O+ at O(0,0,.1173), H(0,+/-.7572,-.4692).
# H7 alternates 0.74 and 1.50 Å along z.
@pytest.mark.parametrize(
    "geometry,charge,n_beta,hf,total,roots",
    [
        # beta, alpha, beta, alpha
        (
            _oh,
            0,
            4,
            -74.36263327684213,
            -74.38712682144448,
            [8.254105137397739, 17.493212897823106, 17.50906054320098, 17.556448216523457],
        ),
        # beta, alpha, beta, beta
        (
            _h2o_pyscf_frame,
            1,
            4,
            -74.65589871362084,
            -74.69482492959142,
            [-8.605356982656742, 2.257332114348298, 2.4906282279666625, 4.289574522617364],
        ),
        # Both sectors (51 and 70 determinants) require Davidson corrections.
        (
            _h7,
            0,
            3,
            -3.786959644302909,
            -3.847826105786056,
            [6.890386145225933, 14.00337166767131, 14.163954959101753],
        ),
    ],
)
def test_eom_ea_ccsd_signed_roots(geometry, charge, n_beta, hf, total, roots):
    frame = geometry()
    n_alpha = n_beta + 1
    mf = atv.scf.UHF("STO-3G", n_alpha, n_beta, charge=charge, tol=1e-11, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(mf.tol, residual=1e-8)
    cc = atv.scf.UCCSD(mf)
    cc.set_max_iter(200)
    result = cc.eom_ea_ccsd(frame, n_states=len(roots))
    assert (mf.n_alpha, mf.n_beta, mf.electron_count) == (n_alpha, n_beta, n_alpha + n_beta)
    assert mf.energy() == pytest.approx(hf, abs=1e-7)
    assert result.e_ccsd_ha == pytest.approx(total, abs=1e-7)
    assert result.e_corr_ha == pytest.approx(total - hf, abs=1e-7)
    assert isinstance(result, atv.scf.EOMEACCSDResult)
    assert result.converged and 0 < result.ccsd_iterations <= 200
    assert result.energy_ev == pytest.approx(roots, abs=1e-5, rel=0)
    assert len(result.residual_norm_ha) == len(roots)
    assert all(0 <= r < 1e-9 for r in result.residual_norm_ha)
    assert frame.meta["energy"] == pytest.approx(result.e_ccsd_ha * 27.211386245988, abs=1e-8)
    for field in ("energy_ev", "residual_norm_ha", "e_ccsd_ha", "e_corr_ha", "ccsd_iterations", "converged"):
        with pytest.raises(AttributeError):
            setattr(result, field, getattr(result, field))


def test_eom_ea_ccsd_keeps_both_spin_projections():
    # Spin reversal symmetry of singlet H2 gives two projections of the same doublet.
    frame = h2_frame()
    frame.meta["units_style"] = "real"
    result = atv.scf.UCCSD(atv.scf.UHF("STO-3G", 1, 1)).eom_ea_ccsd(frame, 2)
    assert result.energy_ev[0] == pytest.approx(result.energy_ev[1], abs=1e-9)
    assert frame.meta["energy"] == pytest.approx(result.e_ccsd_ha * 627.50947)


def test_eom_ea_ccsd_preserves_parent_on_failure():
    frame = _oh()
    frame.meta["energy"] = 42.0
    mf = atv.scf.UHF("STO-3G", 5, 4, tol=1e-11)
    mf.set_init_guess("minao")
    cc = atv.scf.UCCSD(mf)
    cc.set_max_iter(1)
    for count in (-1, 0, 26):
        with pytest.raises(ValueError, match="count"):
            cc.eom_ea_ccsd(frame, count)
    with pytest.raises(ValueError, match="did not converge"):
        cc.eom_ea_ccsd(frame)
    mf.set_ecp("def2-ECP")
    with pytest.raises(ValueError, match="exact integrals"):
        cc.eom_ea_ccsd(frame)
    assert frame.meta["energy"] == 42.0
