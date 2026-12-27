"""Pin translation trials from the independent RNG replay."""

import json

from lammps import lammps
from pin_mc_nvt import PAIR
from pin_radial import run

TRIALS = {
    "cross": "11.961287516161113 3.6743261933292883 5.0057246082936233",
    "reject": "1.53475201097792 2.161448071858818 6.824129722084763",
    "continue": "0.8222957057957778 3.317265925317729 6.361698949056258",
    "depart": "10.56732324607433 4.050911280726689 6.2244815548366255",
    "reuse": "0.15741420834580722 4.4248618295657645 4.256712104696732",
}

if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        version = sim.version()
        if version != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {version}")
        for state, end in TRIALS.items():
            values = run(sim, PAIR, end, origin=1.25)
            print(
                json.dumps(
                    dict(LAMMPS=version, state=state, values=values), allow_nan=False
                )
            )
