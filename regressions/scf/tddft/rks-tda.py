"""Replay the H2 and benzene singlets and complete CH4 Tamm-Dancoff spectra."""

import json
from pathlib import Path

import numpy as np
from rks_response import frame_for

from atomiverse import ExcitationChannel, RKS, RKSTDA

ARCHIVED_H2_EV = {"lda,vwn": 26.44300291, "b3lyp": 25.928364822972}


def replay(pin):
    xc = {"lda,vwn": "LSDA", "b3lyp": "B3LYP"}[pin["xc"]]
    h2 = pin["geom"] == "h2"
    n = {"h2": 1, "ch4": 20, "benzene": 1}[pin["geom"]]
    assert pin["method"] == "rks-tda" and pin["nstates"] == n
    assert pin["td_converged"] == [True] * n
    tol = pin["conv_tol"]
    if h2:
        tol = 1e-9 if xc == "LSDA" else 1e-10
    mf = RKS(pin["basis"].upper(), xc, tol=tol)
    mf.grid = "SG0" if h2 else "MatchPySCF"
    mf.run(frame_for(pin))
    assert mf.converged()
    channel = ExcitationChannel[pin["channel"]]
    result = RKSTDA(mf).run(n, channel)
    assert result.tda and result.channel == channel and result.alda == (xc == "LSDA")
    energies = result.energy_ev
    assert energies.shape == (n,) and np.isfinite(energies).all()
    assert (energies > 0).all() and (np.diff(energies) >= 0).all()
    ref = np.asarray(pin["excitation_ev"])
    assert ref.shape == energies.shape
    error = np.max(abs(energies - ref))
    assert error < (0.05 if h2 else 1e-4), (energies, ref)
    if h2:
        assert abs(energies[0] - ARCHIVED_H2_EV[pin["xc"]]) < 0.05
    if channel == ExcitationChannel.triplet:
        assert not result.transition_dipole_au.any()
        assert not result.oscillator_strength.any()
    energies[:] = np.nan
    assert np.isfinite(result.energy_ev).all()
    print(json.dumps(dict(geom=pin["geom"], xc=xc, channel=pin["channel"],
                          pyscf=pin["pyscf"], max_error_ev=error,
                          energy_ev=result.energy_ev.tolist())))


if __name__ == "__main__":
    for line in Path(__file__).with_suffix(".jsonl").read_text().splitlines():
        replay(json.loads(line))
