"""RHF CIS reference lifetime and result ownership."""

import gc

import numpy as np
import pytest

import atomiverse as av
from test_hf_bindings import h2_frame, scf


def test_run_requires_reference():
    assert av.TDA is scf.TDA
    with pytest.raises(RuntimeError, match="no SCF result"):
        av.TDA(av.RHF("STO-3G")).run(1)


@pytest.fixture
def cis():
    rhf = av.RHF("STO-3G")
    rhf.run(h2_frame())
    assert rhf.converged()
    return av.TDA(rhf)


@pytest.mark.parametrize("count", [-1, 0, 2])
def test_run_rejects_invalid_root_count(cis, count):
    with pytest.raises(ValueError, match="n_states"):
        cis.run(count)


def test_run_retains_reference_and_returns_owned_arrays(cis):
    gc.collect()
    result = cis.run(n_states=1)
    assert isinstance(result, av.ExcitedStatesResult)
    assert result.channel == av.ExcitationChannel.singlet
    assert result.tda and not result.alda
    for name, shape in (
        ("energy_ev", (1,)),
        ("oscillator_strength", (1,)),
        ("transition_dipole_au", (1, 3)),
    ):
        values = getattr(result, name)
        assert values.dtype == np.float64 and values.shape == shape
        values[:] = np.nan
        assert np.isfinite(getattr(result, name)).all()
        with pytest.raises(AttributeError):
            setattr(result, name, values)

    energy = result.energy_ev
    del result
    triplet = cis.run(1, channel=av.ExcitationChannel.triplet)
    assert triplet.channel == av.ExcitationChannel.triplet
    np.testing.assert_array_equal(triplet.transition_dipole_au, 0)
    np.testing.assert_array_equal(triplet.oscillator_strength, 0)
    assert 0 < triplet.energy_ev[0] < energy[0]
    np.testing.assert_array_equal(cis.run(1).energy_ev, energy)


@pytest.mark.parametrize("pair", [(0, 0), (-1, 0), (0, 1)])
def test_nac_rejects_invalid_h2_pair(cis, pair):
    frame = h2_frame()
    original = cis.run(1).energy_ev
    for method in (cis.nac_vectors, cis.nac_strength):
        with pytest.raises(ValueError):
            method(frame, *pair)
    np.testing.assert_array_equal(cis.run(1).energy_ev, original)
