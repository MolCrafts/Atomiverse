import json
from pathlib import Path

import numpy as np
from rks_response import HA_EV, frame_for

from atomiverse import ExcitationChannel, RKS, RKSTDA

for line in Path(__file__).with_name("td-rsh.jsonl").read_text().splitlines():
    pin = json.loads(line)
    mf = RKS("STO-3G", "CAMB3LYP", tol=pin["conv_tol"])
    mf.grid = "MatchPySCF"
    mf.run(frame_for(pin))
    assert mf.converged()
    channel = ExcitationChannel[pin["channel"]]
    result = RKSTDA(mf).run(3, channel)
    assert result.tda and result.channel == channel and result.energy_ev.shape == (3,)
    if channel == ExcitationChannel.triplet:
        assert (
            not result.transition_dipole_au.any()
            and not result.oscillator_strength.any()
        )
    error = np.max(abs(result.energy_ev / HA_EV - pin["excitation_ha"]))
    print(
        json.dumps(dict(channel=pin["channel"], pyscf=pin["pyscf"], max_error_ha=error))
    )
    assert error <= 1e-6
