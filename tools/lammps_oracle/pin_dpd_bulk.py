"""Print replica index, fix sample and final momentum for one DPD bulk run."""

import argparse
import json
from pathlib import Path

from lammps import lammps

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replica", type=int, choices=range(32))
    i = parser.parse_args().replica
    deck = (Path(__file__).parent / "inputs/dpd/in.bulk").read_text()
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Requires one rank of LAMMPS 20250722")
        sim.commands_string(deck.format(seed=37291 + 101 * i, velocity_seed=84391 + 107 * i))
        velocity = sim.gather_atoms("v", 1, 3)
        momentum = [sum(velocity[d::3]) for d in range(3)]
        print(json.dumps([i, sim.extract_fix("sample", 0, 0), *momentum], allow_nan=False))
