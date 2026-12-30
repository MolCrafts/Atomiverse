"""Open-shell real-time HF impulse response through the public Python API."""

import atomiverse as atv
import numpy as np
import pytest
from test_scf import _HAS_HF, _h2o_pyscf_frame, _make_frame

pytestmark = pytest.mark.skipif(not _HAS_HF, reason="requires ATV_BUILD_HF")

KICK = [0.003, -0.002, 0.004]


def test_run_spin_response():
    hf = atv.scf.UHF("STO-3G", 5, 4, charge=1, tol=1e-11, max_iter=500)
    hf.set_init_guess("minao")
    hf.set_diis(8, 1)
    hf.set_damping(0.0)
    old = hf.residual_tol
    frame = _h2o_pyscf_frame()
    trace = atv.scf.RTTDHF(hf, 0.02, 3, KICK, frozen=True, stride=2).run(frame)
    assert hf.converged() and hf.residual_tol == old
    # PySCF 2.15.1 water cation energy pinned by RTPropagator.SampleMatchesUnrestrictedImpulse.
    assert hf.energy() == pytest.approx(-74.65589871362083, rel=0, abs=1e-11)
    assert frame.meta["energy"] == pytest.approx(hf.energy() * 27.211386245988, rel=1e-12)
    samples = trace.samples
    assert [s.time for s in samples] == [0.0, 0.0, 0.02, 0.04, 0.06]
    assert [i for i, s in enumerate(samples) if s.density] == [0, 1, 3, 4]
    assert len(samples[-1].density) == trace.nao**2
    assert len(samples[-1].dipole) == 3
    assert samples[-1].spin_electrons == pytest.approx((5, 4), rel=0, abs=1e-9)
    with pytest.raises(AttributeError):
        samples[0].spin_electrons = (4, 5)
    charges, spins = hf.mulliken()
    assert sum(charges) == pytest.approx(1)
    assert sum(spins) == pytest.approx(1)


def test_run_restores_residual_on_failure():
    hf = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=1)
    hf.set_convergence(hf.tol, residual=1e-6)
    with pytest.raises(RuntimeError):
        atv.scf.RTTDHF(hf, 0.02, 1, KICK).run(_h2o_pyscf_frame())
    assert hf.residual_tol == 1e-6


@pytest.mark.parametrize("counts", [(1, 0), (0, 1)])
def test_run_retains_temporary_reference_with_one_empty_channel(counts):
    frame = _make_frame([1, 1], [1.008, 1.008], [(0, 0, 0), (0, 0, 1.1)])
    method = atv.scf.RTTDHF(atv.scf.UHF("STO-3G", *counts, charge=1), 0.02, 3, KICK)
    for sample in method.run(frame).samples:
        np.testing.assert_allclose(sample.spin_electrons, counts, rtol=0, atol=1e-9)
        assert sample.electrons == pytest.approx(1)
