"""Full RHF response through the public Python binding."""

import gc

import numpy as np
import pytest

import atomiverse as av
from test_hf_bindings import h2_frame, scf


def test_run_requires_reference():
    assert av.TDHF is scf.TDHF
    with pytest.raises(RuntimeError, match="TDHF::run: no SCF result"):
        av.TDHF(av.RHF("STO-3G")).run(1)


@pytest.fixture
def response():
    rhf = av.RHF("STO-3G")
    rhf.run(h2_frame())
    assert rhf.converged()
    return av.TDHF(rhf)


@pytest.mark.parametrize("count", [-1, 0, 2])
def test_run_rejects_invalid_count(response, count):
    with pytest.raises(ValueError, match=f"n_states = {count} "):
        response.run(count)


def test_run_retains_reference_and_returns_owned_arrays(response):
    gc.collect()
    singlet = response.run(n_states=1)
    assert isinstance(singlet, av.ExcitedStatesResult)
    assert singlet.channel == av.ExcitationChannel.singlet
    assert not singlet.tda and not singlet.alda
    energy = singlet.energy_ev
    strength = singlet.oscillator_strength
    dipole = singlet.transition_dipole_au
    del singlet
    gc.collect()

    triplet = response.run(1, channel=av.ExcitationChannel.triplet)
    assert triplet.channel == av.ExcitationChannel.triplet
    assert not triplet.tda and not triplet.alda
    np.testing.assert_array_equal(triplet.transition_dipole_au, 0)
    np.testing.assert_array_equal(triplet.oscillator_strength, 0)
    assert energy.shape == strength.shape == (1,)
    assert dipole.shape == (1, 3)
    assert 0 < triplet.energy_ev[0] < energy[0]
    assert strength[0] > 0 and np.linalg.norm(dipole) > 0
    np.testing.assert_array_equal(
        response.run(1, av.ExcitationChannel.singlet).energy_ev, energy
    )


def test_run_rejects_unstable_triplet():
    rhf = av.RHF("STO-3G")
    rhf.run(h2_frame(1.5))
    assert rhf.converged()
    with pytest.raises(
        RuntimeError, match=r"triplet \(A \+ B\) block of the reference is unstable"
    ):
        av.TDHF(rhf).run(1, av.ExcitationChannel.triplet)
