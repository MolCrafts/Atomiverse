"""Curvatures of converged restricted open-shell determinants."""

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import diatomic_frame
from test_scf import _make_frame

# PySCF 2.15.1, spherical ROHF, symmetry off, geometries in Å. MINAO,
# DIIS 12 from cycle 1, damping 0, energy 1e-11 Ha, gradient 1e-8.
# Dense eigvalsh of 2*gen_g_hop_rohf and rohf_stability(return_status=True,
# nroots=1, tol=1e-14). Energy and curvature in Hartree.


@pytest.mark.parametrize(
    "basis,alpha,beta,energy,minimum,stable",
    [
        ("STO-3G", 2, 1, -1.533922813240201, 0.35355800092903567, True),
        ("STO-3G", 9, 7, -147.6321669906824, -0.061321931585940154, False),
        ("def2-SVP", 9, 7, -149.47044122458985, -0.025413433966925164, False),
    ],
)
def test_run_matches_stationary_minimum_without_changing_reference(basis, alpha, beta, energy, minimum, stable):
    if alpha == 2:
        frame = _make_frame([1] * 3, [1.008] * 3, [(0, 0, z) for z in (-0.9, 0, 0.9)])
    else:
        frame = diatomic_frame(1.2075, element=8, mass=15.999)
    mf = atv.scf.ROHF(basis, alpha, beta)
    mf.set_init_guess("minao")
    mf.set_diis(12, start=1)
    mf.set_damping(0.0)
    mf.set_convergence(1e-11, residual=1e-8)
    mf.calc_energy(frame)
    assert mf.converged()
    assert mf.energy() == pytest.approx(energy, abs=1e-8, rel=0)
    before = mf.energy(), frame.meta["energy"]
    positions = np.array(frame["atoms"]["z"]).copy()
    result = atv.scf.Stability(mf).run()
    assert isinstance(result, atv.scf.ROHFStabilityResult)
    assert result.internal_eigenvalue == pytest.approx(minimum, abs=1e-6, rel=0)
    assert result.internal_stable is stable
    assert (mf.energy(), frame.meta["energy"]) == before
    np.testing.assert_array_equal(frame["atoms"]["z"], positions)
    with pytest.raises(AttributeError):
        result.internal_eigenvalue = 0.0
    with pytest.raises(AttributeError):
        result.internal_stable = True


def test_run_keeps_latest_reference_alive_and_owns_previous_result():
    mf = atv.scf.ROHF("STO-3G", 9, 7)
    mf.set_init_guess("minao")
    mf.set_diis(12, start=1)
    mf.set_damping(0.0)
    mf.set_convergence(1e-11, residual=1e-8)
    analysis = atv.scf.ROHFStability(mf)
    mf.calc_energy(diatomic_frame(1.2075, element=8, mass=15.999))
    first = analysis.run()
    mf.set_ecp("def2-ECP")
    mf.set_ecp("")
    with pytest.raises(RuntimeError, match="converged"):
        analysis.run()
    mf.calc_energy(diatomic_frame(1.6, element=8, mass=15.999))
    del mf
    second = analysis.run()
    del analysis
    assert first.internal_eigenvalue == pytest.approx(-0.061321931585940154, abs=1e-6, rel=0)
    assert second.internal_eigenvalue == pytest.approx(-0.621897351943571, abs=1e-6, rel=0)


def test_run_requires_convergence():
    mf = atv.scf.ROHF("STO-3G", 9, 7, max_iter=1)
    analysis = atv.scf.Stability(mf)
    with pytest.raises(RuntimeError, match="converged"):
        analysis.run()
    mf.calc_energy(diatomic_frame(1.2075, element=8, mass=15.999))
    assert not mf.converged()
    with pytest.raises(RuntimeError, match="converged"):
        analysis.run()
