"""Stationary real UHF minima, in Hartree, and reference lifetime."""

import atomiverse as atv
import pytest
from test_hf_bindings import h2_frame
from test_scf import _h2o_pyscf_frame

# PySCF 2.15.1, Cartesian UHF with a spin-symmetric one-electron guess,
# no point group, energy 1e-11 Ha and gradient 1e-8. Lowest eigh roots of
# 2*gen_g_hop_uhf and both _gen_hop_uhf_external matrices in that order.


def test_run_reads_latest_reference_and_owns_results():
    mf = atv.scf.UHF("STO-3G", 1, 1)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-8)
    analysis = atv.scf.Stability(mf)
    mf.calc_energy(h2_frame(0.74))
    short = analysis.run()
    mf.calc_energy(h2_frame(1.50))
    assert mf.energy() == pytest.approx(-0.9108735545943867, abs=1e-8)
    del mf
    stretched = analysis.run()
    del analysis
    assert isinstance(short, atv.scf.UHFStabilityResult)
    assert short.internal_eigenvalue == pytest.approx(0.8095509767595406, abs=1e-6)
    assert short.real_to_complex_eigenvalue == pytest.approx(0.7671964124101643, abs=1e-6)
    assert short.uhf_to_ghf_eigenvalue == pytest.approx(0.4047754883797704, abs=1e-6)
    assert short.internal_stable and short.real_to_complex_stable and short.uhf_to_ghf_stable
    assert stretched.internal_eigenvalue == pytest.approx(-0.41849432573047585, abs=1e-6)
    assert stretched.real_to_complex_eigenvalue == pytest.approx(0.24982470925416567, abs=1e-6)
    assert stretched.uhf_to_ghf_eigenvalue == pytest.approx(-0.20924716286523795, abs=1e-6)
    assert not stretched.internal_stable and stretched.real_to_complex_stable and not stretched.uhf_to_ghf_stable
    with pytest.raises(AttributeError):
        stretched.internal_stable = True


def test_run_requires_convergence():
    mf = atv.scf.UHF("6-31G", 5, 4, charge=1, max_iter=1)
    analysis = atv.scf.UHFStability(mf)
    with pytest.raises(RuntimeError, match="converged"):
        analysis.run()
    mf.calc_energy(_h2o_pyscf_frame())
    assert not mf.converged()
    with pytest.raises(RuntimeError, match="converged"):
        analysis.run()
