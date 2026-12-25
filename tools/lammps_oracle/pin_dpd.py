"""Emit tag-ordered DPD dimer pins in LJ units from LAMMPS stable_22Jul2025."""

import json
from pathlib import Path

from lammps import lammps

DIMER = (Path(__file__).parent / "inputs/dpd/in.dimer").read_text()
# name, first x, second xyz, second type, temperature, friction
CASES = [
    ("scalar", 4, "4.75 4.5 4.25", 1, 1, 0),
    ("image", 11.75, "0.5 4.5 4.25", 2, 1, 0),
    ("drag", 11.75, "0.5 4.5 4.25", 2, 0, 4.5),
    ("overlap", 0, "5e-11 4 4", 1, 1, 4.5),
    ("epsilon", 0, "1e-10 4 4", 1, 1, 0),
    ("cutoff", 0, "2.5 4 4", 1, 1, 0),
    ("thermal", 4, "4.75 4.5 4.25", 1, 1, 4.5),
]

if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Requires one rank of LAMMPS 20250722")
        for name, x, end, kind, temperature, gamma in CASES:
            sim.commands_string(
                DIMER.format(x=x, end=end, kind=kind, temperature=temperature, gamma=gamma)
            )
            pressure = sim.extract_compute("pv", 0, 1)
            values = [
                sim.get_thermo("pe"),
                *sim.gather_atoms("f", 1, 3),
                sim.get_thermo("vol"),
                sim.extract_global("nktv2p"),
                *(pressure[i] for i in range(6)),
            ]
            print(json.dumps({name: values}, allow_nan=False))
