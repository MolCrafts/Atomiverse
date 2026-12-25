"""Print single-rank LAMMPS frozen-wall NVE references in atom ID order."""

import json
from pathlib import Path

from lammps import lammps

DECK = Path(__file__).parent / "inputs" / "freeze" / "in.freeze"


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {sim.version()}")
        sim.file(str(DECK))
        for step in (0, 1, 10, 100):
            if step:
                sim.command(f"run {step} upto pre no post no")
            pressure = sim.extract_compute("pv", 0, 1)
            scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
            values = [
                sim.get_thermo("pe"),
                sim.get_thermo("ke"),
                sim.extract_compute("mobile_temp", 0, 0),
                *sim.gather_atoms("x", 1, 3),
                *sim.gather_atoms("v", 1, 3),
                *sim.gather_atoms("f", 1, 3),
                *(pressure[i] * scale for i in range(6)),
            ]
            print(json.dumps({f"freeze/{step}": values}, allow_nan=False))
