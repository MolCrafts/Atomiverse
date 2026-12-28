"""Check the lowest positive singlet for the STO-3G water chains."""

import json
from pathlib import Path

import atomiverse as av
import numpy as np
from tdhf import reference


def chain(n):
    xyz = [(4.0 * i, y, z) for i in range(n)
           for y, z in ((0.0, 0.1173), (0.7572, -0.4692), (-0.7572, -0.4692))]
    return reference([8, 1, 1] * n, xyz, "STO-3G", box=120.0, gradient=1e-12, guess="minao")


if __name__ == "__main__":
    for line in Path(__file__).with_suffix(".jsonl").read_text().splitlines():
        pin = json.loads(line)
        rhf = chain(pin["natm"] // 3)
        result = av.TDHF(rhf).run(1, av.ExcitationChannel.singlet)
        energy = float(result.energy_ev[0]) / 27.211386245988
        print(json.dumps(dict(geom=pin["geom"], cycles=rhf.iterations(), singlet_ha=energy,
                              pyscf=pin["pyscf"], reference_ha=pin["excitation_ha"][0])), flush=True)
        np.testing.assert_allclose(energy, pin["excitation_ha"][0], rtol=0, atol=1e-6)
