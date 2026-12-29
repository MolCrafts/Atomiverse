"""Open-shell real-time HF impulse response through the public Python API."""

from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from test_scf import _HAS_HF, _h2o_pyscf_frame, _make_frame, _o2_frame

pytestmark = pytest.mark.skipif(not _HAS_HF, reason="requires ATV_BUILD_HF")

KICK = [0.003, -0.002, 0.004]


# PySCF 2.15.1, Cartesian STO-3G, MINAO (no symmetry breaking), DIIS(8,1),
# energy 1e-11 Ha and get_grad 1e-12/sqrt(2) Ha. O2 triplet at 1.2075 Å,
# water cation doublet at O(0,0,.1173), H(0,±.7572,-.4692) Å.
# kernel() energies below. Each table row is nuclear minus Tr(r P) and
# Tr(S P_spin) at 0-, 0+, then 20 steps of .02 au. Full density conjugation
# by Hermitian eigendecomposition, first frozen, then exponential midpoint
# using UHF.get_jk(hermi=1) and get_fock(cycle=-1) at start and half time.
@pytest.mark.parametrize(
    "index, geometry, counts, charge, energy",
    [(0, _o2_frame, (9, 7), 0, -147.63394678545026), (2, _h2o_pyscf_frame, (5, 4), 1, -74.65589871362083)],
)
def test_run_spin_response(index, geometry, counts, charge, energy):
    pin = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/rt_td_uhf.npy")
    traces = []
    for offset, frozen in enumerate((True, False)):
        hf = atv.scf.UHF("STO-3G", *counts, charge=charge, tol=1e-11, max_iter=500)
        hf.set_init_guess("minao")
        hf.set_diis(8, 1)
        hf.set_damping(0.0)
        old = hf.residual_tol
        frame = geometry()
        trace = atv.scf.RTTDHF(hf, 0.02, 20, KICK, frozen=frozen, stride=6).run(frame)
        assert hf.converged() and hf.residual_tol == old
        assert hf.energy() == pytest.approx(energy, rel=0, abs=1e-11)
        assert frame.meta["energy"] == pytest.approx(hf.energy() * 27.211386245988, rel=1e-12)
        samples = trace.samples
        assert [s.time for s in samples] == [0.0] + [0.02 * i for i in range(21)]
        assert [i for i, s in enumerate(samples) if s.density] == [0, 1, 7, 13, 19, 21]
        assert len(samples[-1].density) == trace.nao**2
        expected = pin[index + offset]
        dipoles = np.array([s.dipole for s in samples])
        spins = np.array([s.spin_electrons for s in samples])
        np.testing.assert_allclose(dipoles, expected[:, :3], rtol=0, atol=1e-6)
        np.testing.assert_allclose(spins, expected[:, 3:], rtol=0, atol=1e-9)
        assert np.max(np.abs(spins - counts)) <= 1e-9
        assert max(s.hermiticity for s in samples) <= 1e-11
        assert max(s.idempotency for s in samples) <= 1e-9
        traces.append(dipoles)
    assert np.max(np.abs(traces[0][2:] - traces[1][2:])) > 1e-4


def test_run_restores_residual_on_failure():
    hf = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=1)
    hf.set_convergence(hf.tol, residual=1e-6)
    with pytest.raises(RuntimeError):
        atv.scf.RTTDHF(hf, 0.02, 1, KICK).run(_h2o_pyscf_frame())
    assert hf.residual_tol == 1e-6


def test_run_without_kick_preserves_projector():
    hf = atv.scf.UHF("STO-3G", 5, 4, charge=1, max_iter=500)
    samples = atv.scf.RTTDHF(hf, 0.02, 50, [0, 0, 0]).run(_h2o_pyscf_frame()).samples
    charges, spins = hf.mulliken()
    assert sum(charges) == pytest.approx(1)
    assert sum(spins) == pytest.approx(1)
    for sample in samples:
        np.testing.assert_allclose(sample.density, samples[0].density, rtol=0, atol=1e-9)
    with pytest.raises(AttributeError):
        samples[0].spin_electrons = (4, 5)


@pytest.mark.parametrize("counts", [(1, 0), (0, 1)])
def test_run_retains_temporary_reference_with_one_empty_channel(counts):
    frame = _make_frame([1, 1], [1.008, 1.008], [(0, 0, 0), (0, 0, 1.1)])
    method = atv.scf.RTTDHF(atv.scf.UHF("STO-3G", *counts, charge=1), 0.02, 3, KICK)
    for sample in method.run(frame).samples:
        np.testing.assert_allclose(sample.spin_electrons, counts, rtol=0, atol=1e-9)
        assert sample.electrons == pytest.approx(1)


def test_run_equal_spins_matches_restricted_density():
    frame = _make_frame([1, 1], [1.008, 1.008], [(0, 0, 0), (0, 0, 0.74)])
    restricted = atv.scf.RHF("STO-3G")
    unrestricted = atv.scf.UHF("STO-3G", 1, 1)
    # UHF normalizes the rounded STO-3G contractions. Convert RHF's AO
    # density into the same basis, P' = diag(norm) P diag(norm).
    _, overlap = restricted.initial_density(frame, with_overlap=True)
    norms = np.sqrt(np.diag(overlap))
    scale = np.outer(norms, norms).ravel(order="F")
    rhf = atv.scf.RTTDHF(restricted, 0.02, 10, KICK).run(frame)
    uhf = atv.scf.RTTDHF(unrestricted, 0.02, 10, KICK).run(frame)
    for r, u in zip(rhf.samples, uhf.samples, strict=True):
        assert r.spin_electrons is None
        np.testing.assert_allclose(u.density, scale * r.density, rtol=0, atol=1e-10)
        np.testing.assert_allclose(u.dipole, r.dipole, rtol=0, atol=1e-10)
