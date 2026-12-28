"""Restricted KS Tamm-Dancoff admission, lifetime and result semantics."""

import gc

import numpy as np
import pytest

import atomiverse as atv
from test_hf_bindings import h2_frame, scf
from test_scf import _h2o_pyscf_frame


def test_constructor_requires_rks():
    assert atv.scf.RKSTDA is scf.RKSTDA
    with pytest.raises(TypeError):
        atv.scf.RKSTDA(atv.scf.RHF("STO-3G"))


def test_run_requires_converged_reference():
    mf = atv.scf.RKS("STO-3G", "PBE", max_iter=1)
    response = atv.scf.RKSTDA(mf)
    with pytest.raises(RuntimeError, match="no SCF result"):
        response.solve(1)
    mf.calc_energy(_h2o_pyscf_frame())
    assert not mf.converged()
    with pytest.raises(RuntimeError, match="no SCF result"):
        response.solve(1)


def test_run_requires_cam_reference():
    with pytest.raises(RuntimeError, match="no SCF result"):
        atv.scf.RKSTDA(atv.scf.RKS("STO-3G", "CAMB3LYP")).solve(1)


@pytest.fixture(scope="module", params=["LSDA", "B3LYP", "CAMB3LYP"])
def response(request):
    mf = atv.scf.RKS("STO-3G", request.param)
    mf.calc_energy(h2_frame())
    assert mf.converged()
    return scf.TDA(mf), request.param


def test_run_rejects_invalid_count(response):
    td, _ = response
    for count in (-1, 0, 2):
        with pytest.raises(ValueError, match="n_states"):
            td.solve(count)


def test_run_retains_reference_and_returns_owned_arrays(response):
    td, xc = response
    gc.collect()
    singlet = td.solve(n_states=1)
    assert isinstance(singlet, atv.scf.ExcitedStatesResult)
    assert singlet.channel == atv.scf.ExcitationChannel.singlet
    assert singlet.tda and singlet.alda == (xc == "LSDA")
    energy = singlet.energy_ev
    for name in ("energy_ev", "oscillator_strength", "transition_dipole_au"):
        getattr(singlet, name)[:] = np.nan
        assert np.isfinite(getattr(singlet, name)).all()
    del singlet
    dark = td.solve(1, channel=atv.scf.ExcitationChannel.triplet)
    assert dark.channel == atv.scf.ExcitationChannel.triplet
    assert dark.tda and dark.alda == (xc == "LSDA")
    assert not dark.transition_dipole_au.any() and not dark.oscillator_strength.any()
    assert 0 < dark.energy_ev[0] < energy[0]


def test_full_response_rejects_converged_cam():
    mf = atv.scf.RKS("STO-3G", "CAMB3LYP")
    mf.calc_energy(h2_frame())
    assert mf.converged()
    with pytest.raises(ValueError, match="range-separated"):
        scf.TDDFT(mf).solve(1)
