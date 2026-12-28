"""Restricted KS Tamm-Dancoff admission, lifetime and result semantics."""

import gc

import numpy as np
import pytest

import atomiverse as av
from test_hf_bindings import h2_frame, scf
from test_scf import _h2o_pyscf_frame


def test_constructor_requires_rks():
    assert av.RKSTDA is scf.RKSTDA
    with pytest.raises(TypeError):
        av.RKSTDA(av.RHF("STO-3G"))


def test_run_requires_converged_reference():
    mf = av.RKS("STO-3G", "PBE", max_iter=1)
    response = av.RKSTDA(mf)
    with pytest.raises(RuntimeError, match="no SCF result"):
        response.run(1)
    mf.run(_h2o_pyscf_frame())
    assert not mf.converged()
    with pytest.raises(RuntimeError, match="no SCF result"):
        response.run(1)


def test_run_requires_cam_reference():
    with pytest.raises(RuntimeError, match="no SCF result"):
        av.RKSTDA(av.RKS("STO-3G", "CAMB3LYP")).run(1)


@pytest.fixture(scope="module", params=["LSDA", "B3LYP", "CAMB3LYP"])
def response(request):
    mf = av.RKS("STO-3G", request.param)
    mf.run(h2_frame())
    assert mf.converged()
    return scf.TDA(mf), request.param


def test_run_rejects_invalid_count(response):
    td, _ = response
    for count in (-1, 0, 2):
        with pytest.raises(ValueError, match="n_states"):
            td.run(count)


def test_run_retains_reference_and_returns_owned_arrays(response):
    td, xc = response
    gc.collect()
    singlet = td.run(n_states=1)
    assert isinstance(singlet, av.ExcitedStatesResult)
    assert singlet.channel == av.ExcitationChannel.singlet
    assert singlet.tda and singlet.alda == (xc == "LSDA")
    energy = singlet.energy_ev
    for name in ("energy_ev", "oscillator_strength", "transition_dipole_au"):
        getattr(singlet, name)[:] = np.nan
        assert np.isfinite(getattr(singlet, name)).all()
    del singlet
    dark = td.run(1, channel=av.ExcitationChannel.triplet)
    assert dark.channel == av.ExcitationChannel.triplet
    assert dark.tda and dark.alda == (xc == "LSDA")
    assert not dark.transition_dipole_au.any() and not dark.oscillator_strength.any()
    assert 0 < dark.energy_ev[0] < energy[0]


def test_full_response_rejects_converged_cam():
    mf = av.RKS("STO-3G", "CAMB3LYP")
    mf.run(h2_frame())
    assert mf.converged()
    with pytest.raises(ValueError, match="range-separated"):
        scf.TDDFT(mf).run(1)
