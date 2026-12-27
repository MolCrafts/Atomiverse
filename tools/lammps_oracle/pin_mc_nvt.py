"""Print shifted LJ dimer observables for the NVT transaction case."""

import json

from lammps import lammps
from pin_radial import run

PAIR = """pair_style lj/cut 3
pair_coeff * * 1 1
pair_modify shift yes"""


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        version = sim.version()
        if version != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {version}")
        for state, x in [("A", 0.25), ("B", 11.75), ("outside", 5)]:
            values = run(sim, PAIR, f"{x} 4.5 4.25", origin=1.25)
            print(
                json.dumps(
                    {"LAMMPS": version, "state": state, "values": values},
                    allow_nan=False,
                )
            )
