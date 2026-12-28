"""Full RHF response through the public Python binding."""

import gc

import numpy as np
import pytest

import atomiverse as atv
from test_hf_bindings import h2_frame, scf


def test_run_requires_reference():
    assert atv.scf.TDHF is scf.TDHF
    with pytest.raises(RuntimeError, match="TDHF::solve: no SCF result"):
        atv.scf.TDHF(atv.scf.RHF("STO-3G")).solve(1)


@pytest.fixture
def response():
    rhf = atv.scf.RHF("STO-3G")
    rhf.calc_energy(h2_frame())
    assert rhf.converged()
    return atv.scf.TDHF(rhf)


@pytest.mark.parametrize("count", [-1, 0, 2])
def test_run_rejects_invalid_count(response, count):
    with pytest.raises(ValueError, match=f"n_states = {count} "):
        response.solve(count)


def test_run_retains_reference_and_returns_owned_arrays(response):
    gc.collect()
    singlet = response.solve(n_states=1)
    assert isinstance(singlet, atv.scf.ExcitedStatesResult)
    assert singlet.channel == atv.scf.ExcitationChannel.singlet
    assert not singlet.tda and not singlet.alda
    energy = singlet.energy_ev
    strength = singlet.oscillator_strength
    dipole = singlet.transition_dipole_au
    del singlet
    gc.collect()

    triplet = response.solve(1, channel=atv.scf.ExcitationChannel.triplet)
    assert triplet.channel == atv.scf.ExcitationChannel.triplet
    assert not triplet.tda and not triplet.alda
    np.testing.assert_array_equal(triplet.transition_dipole_au, 0)
    np.testing.assert_array_equal(triplet.oscillator_strength, 0)
    assert energy.shape == strength.shape == (1,)
    assert dipole.shape == (1, 3)
    assert 0 < triplet.energy_ev[0] < energy[0]
    assert strength[0] > 0 and np.linalg.norm(dipole) > 0
    np.testing.assert_array_equal(
        response.solve(1, atv.scf.ExcitationChannel.singlet).energy_ev, energy
    )


def test_run_rejects_unstable_triplet():
    rhf = atv.scf.RHF("STO-3G")
    rhf.calc_energy(h2_frame(1.5))
    assert rhf.converged()
    with pytest.raises(
        RuntimeError, match=r"triplet \(A \+ B\) block of the reference is unstable"
    ):
        atv.scf.TDHF(rhf).solve(1, atv.scf.ExcitationChannel.triplet)
