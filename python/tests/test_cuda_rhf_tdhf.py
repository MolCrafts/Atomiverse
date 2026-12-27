"""CUDA dispatch and lifetime of the borrowed standalone RHF solution."""

import gc

import atomiverse as av
import numpy as np
import pytest
from test_hf_bindings import h2_frame, scf, water_frame

pytestmark = pytest.mark.skipif(
    not hasattr(scf, "CudaTDHF"), reason="requires CUDA RHF response"
)


def test_constructor_requires_cuda_reference():
    assert av.CudaTDHF is scf.CudaTDHF
    with pytest.raises(TypeError):
        av.CudaTDHF(av.RHF("STO-3G"))
    with pytest.raises(TypeError):
        av.TDHF(av.CudaUHF("STO-3G", n_alpha=1, n_beta=1))


def test_run_requires_successful_standalone_solve():
    rhf = av.CudaRHF("STO-3G", max_iter=1)
    solver = av.TDHF(rhf)
    with pytest.raises(RuntimeError, match="converged standalone RHF"):
        solver.run(1)
    with pytest.raises(RuntimeError, match="did not converge"):
        rhf.run(water_frame())
    with pytest.raises(RuntimeError, match="converged standalone RHF"):
        solver.run(1)


@pytest.mark.parametrize("name", ["TDHF", "CudaTDHF"])
def test_run_retains_reference_and_returns_owned_spectrum(name):
    rhf = av.CudaRHF("STO-3G", tol=1e-12)
    solver = getattr(av, name)(rhf=rhf)
    assert isinstance(solver, av.CudaTDHF)
    rhf.run(water_frame())
    del rhf
    gc.collect()
    result = solver.run(n_states=3)
    assert isinstance(result, av.ExcitedStatesResult)
    assert result.channel == av.ExcitationChannel.singlet
    assert not result.tda and not result.alda
    energy = result.energy_ev
    strength = result.oscillator_strength
    dipole = result.transition_dipole_au
    del result
    gc.collect()
    triplet = solver.run(3, channel=av.ExcitationChannel.triplet)
    assert triplet.channel == av.ExcitationChannel.triplet
    np.testing.assert_array_equal(triplet.oscillator_strength, 0)
    np.testing.assert_array_equal(triplet.transition_dipole_au, 0)
    assert energy.shape == strength.shape == (3,)
    assert dipole.shape == (3, 3)
    assert energy[0] > 0 and np.all(np.diff(energy) >= 0)
    assert strength.max() > 0 and np.linalg.norm(dipole) > 0
    np.testing.assert_allclose(solver.run(1).energy_ev, energy[:1], atol=1e-9, rtol=0)


def test_run_rejects_invalid_counts_and_unstable_triplet():
    rhf = av.CudaRHF("STO-3G")
    rhf.run(h2_frame(1.5))
    solver = av.TDHF(rhf)
    for count in (-1, 0, 2):
        with pytest.raises(ValueError, match="root count"):
            solver.run(count)
    with pytest.raises(RuntimeError, match=r"unstable A\+B"):
        solver.run(1, av.ExcitationChannel.triplet)
