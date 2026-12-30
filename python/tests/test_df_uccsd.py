"""Molecular UCCSD with the same JK fit in the reference and correlation."""

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import h2_frame
from test_scf import _make_frame, _o2_frame


# PySCF 2.15.1, neutral OH (0.96966 Å) and O2 (1.2075 Å) on z, spherical def2-SVP.
# UHF.density_fit(auxbasis="def2-universal-jkfit", only_dfj=False), MINAO,
# init_guess_breaksym=0, conv_tol=1e-12, conv_tol_grad=1e-9, no damping or shift.
# dfuccsd.UCCSD(mf, frozen=0), conv_tol=1e-12, conv_tol_normt=1e-10.
# Both use DIIS space 8. Output columns mf.e_tot, cc.e_corr and cc.e_tot in Ha.
@pytest.mark.parametrize(
    "na,nb,energies",
    [
        (5, 4, (-75.32506125354661, -0.16521459175509012, -75.4902758453017)),
        (9, 7, (-149.49020422410516, -0.3515220815451933, -149.84172630565035)),
    ],
)
def test_calc_energy_uses_one_fit_for_both_stages(na, nb, energies):
    frame = _o2_frame() if na == 9 else _make_frame([8, 1], [15.999, 1.008], [(0.0, 0.0, 0.0), (0.0, 0.0, 0.96966)])
    mf = atv.scf.UHF("def2-SVP", na, nb, tol=1e-12, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(mf.tol, residual=1e-9)
    mf.set_diis(8, 1)
    mf.set_damping(0.0)
    mf.set_density_fitting("JK", aux_basis="def2-universal-jkfit")
    cc = atv.scf.UCCSD(mf)
    cc.set_max_iter(200)
    result = cc.calc_energy(frame)
    assert (mf.n_alpha, mf.n_beta) == (na, nb)
    assert mf.converged() and result.converged
    assert 0 <= cc.residual_max <= cc.residual_l2 <= 1e-10
    np.testing.assert_allclose([mf.energy(), result.e_corr, result.e_tot], energies, rtol=0, atol=1e-8)
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, rel=0, abs=1e-8)


def test_calc_energy_rejects_partial_fit_before_publishing():
    mf = atv.scf.UHF("STO-3G", 1, 1)
    assert mf.density_fitting == "none"
    assert mf.aux_basis == "def2-universal-jkfit"
    with pytest.raises(ValueError, match="aux_basis"):
        mf.set_density_fitting("JK", aux_basis="def2-SVP")
    with pytest.raises(ValueError, match="mode"):
        mf.set_density_fitting("K")
    mf.set_density_fitting("J")
    frame = h2_frame()
    prior = frame.meta["energy"]
    with pytest.raises(ValueError, match="JK"):
        atv.scf.UCCSD(mf).calc_energy(frame)
    assert frame.meta["energy"] == prior


def test_set_density_fitting_invalidates_the_retained_uhf_reference_on_change():
    mf = atv.scf.UHF("STO-3G", 1, 1)
    mf.set_density_fitting("JK")
    frame = h2_frame()
    mf.calc_energy(frame)
    assert mf.converged()
    stability = atv.scf.UHFStability(mf)
    mf.set_density_fitting("none")
    with pytest.raises(RuntimeError, match="converged reference"):
        stability.run()
    mf.calc_energy(frame)
    mf.set_density_fitting("none")
    assert stability.run().internal_stable


def test_calc_energy_rebuilds_fit_after_geometry_and_mode_changes():
    mf = atv.scf.UHF("STO-3G", 1, 1, tol=1e-12)
    cc = atv.scf.UCCSD(mf)
    for mode, r in (("JK", 0.74), ("JK", 0.82), ("none", 0.82), ("JK", 0.74)):
        mf.set_density_fitting(mode)
        result = cc.calc_energy(h2_frame(r))
        fresh = atv.scf.UHF("STO-3G", 1, 1, tol=1e-12)
        fresh.set_density_fitting(mode)
        expected = atv.scf.UCCSD(fresh).calc_energy(h2_frame(r))
        assert result.e_tot == pytest.approx(expected.e_tot, abs=1e-11, rel=0)


def test_calc_energy_preserves_prior_total_on_failed_amplitude_iteration():
    mf = atv.scf.UHF("STO-3G", 1, 1)
    mf.set_density_fitting("JK")
    cc = atv.scf.UCCSD(mf)
    cc.set_max_iter(1)
    frame = h2_frame()
    prior = frame.meta["energy"]
    with pytest.raises(ValueError, match="amplitudes did not converge"):
        cc.calc_energy(frame)
    assert frame.meta["energy"] == prior
