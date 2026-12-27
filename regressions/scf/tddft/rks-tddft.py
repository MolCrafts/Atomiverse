"""Replay restricted full-response pins through the public Python API."""

import json
from pathlib import Path

from rks_response import check_response, frame_for

from atomiverse import ExcitationChannel, RKS, TDDFT


def replay(pin):
    n = pin["nstates"]
    mf = RKS(pin["basis"].upper(), pin["xc"].upper(), tol=pin["conv_tol"])
    mf.grid = "MatchPySCF"
    mf.run(frame_for(pin))
    assert mf.converged() and abs(mf.energy() - pin["e_tot_ha"]) < 1e-4
    channel = ExcitationChannel[pin["channel"]]
    result = TDDFT(mf).run(n, channel)
    max_error_ev = check_response(pin, result, n)
    e, f, mu = result.energy_ev, result.oscillator_strength, result.transition_dipole_au
    print(json.dumps(dict(geom=pin["geom"], xc=pin["xc"], channel=pin["channel"],
                          pyscf=pin["pyscf"], max_error_ev=max_error_ev,
                          energy_ev=e.tolist(), oscillator_strength=f.tolist(),
                          transition_dipole_au=mu.tolist(), energy_ha=mf.energy())))


if __name__ == "__main__":
    for line in Path(__file__).with_suffix(".jsonl").read_text().splitlines():
        replay(json.loads(line))
