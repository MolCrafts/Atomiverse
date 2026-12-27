"""Check the projected spectrum and transition properties through Python."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from atomiverse import ExcitationChannel, RKS, TDDFT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rks_response import check_response, frame_for


def replay(pin):
    frame = frame_for(pin)
    mf = RKS(pin["basis"].upper(), pin["xc"].upper(), tol=pin["conv_tol"])
    mf.grid = "MatchPySCF"
    mf.conv_tol_grad = pin["conv_tol_grad"]
    channel = ExcitationChannel[pin["channel"]]
    n = len(pin["pairs"])
    start = perf_counter()
    mf.run(frame)
    scf_s = perf_counter() - start
    td = TDDFT(mf)
    result = getattr(td, pin["mode"])(n, *pin["args"], channel=channel)
    elapsed = perf_counter() - start
    assert mf.converged() and abs(mf.energy() - pin["e_tot_ha"]) < 1e-4
    error = check_response(pin, result, n)
    if n == np.size(pin["gaps_ev"]):
        full = td.run(n, channel)
        np.testing.assert_allclose(result.energy_ev, full.energy_ev, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            result.oscillator_strength, full.oscillator_strength, atol=1e-10, rtol=0
        )
    print(
        json.dumps(
            dict(
                geom=pin["geom"],
                xc=pin["xc"],
                channel=pin["channel"],
                mode=pin["mode"],
                args=pin["args"],
                roots=n,
                total=np.size(pin["gaps_ev"]),
                max_error_ev=error,
                ground_error_ha=abs(mf.energy() - pin["e_tot_ha"]),
                basis=pin["basis"],
                grid=mf.grid,
                oracle_grid_level=pin["grid_level"],
                oracle_gradient_tol=pin["conv_tol_grad"],
                oracle_scf_s=pin.get("scf_s"),
                cycles=mf.iterations(),
                t_s=elapsed,
                scf_s=scf_s,
                pyscf=pin["pyscf"],
                oracle_cycles=pin["scf_cycles"],
                oracle_s=pin.get("t_s"),
                tol=mf.conv_tol_grad,
                energy_tol=pin["conv_tol"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("pyscf.jsonl")
    )
    for line in path.read_text().splitlines():
        replay(json.loads(line))
