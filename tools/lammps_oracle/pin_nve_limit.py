"""Print the single-rank LJ trajectory of fix nve/limit in atom ID order."""

import json
from pathlib import Path

from lammps import lammps

if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {sim.version()}")
        sim.file(str(Path(__file__).parent / "inputs/nve_limit/in.nve_limit"))
        for step in range(21):
            if step:
                sim.command("run 1 pre no post no")
            record = {
                "version": sim.version(),
                "step": step,
                "ids": list(sim.gather_atoms("id", 0, 1)),
                "x": list(sim.gather_atoms("x", 1, 3)),
                "v": list(sim.gather_atoms("v", 1, 3)),
                "clips": sim.extract_fix("cap", 0, 0),
            }
            print(json.dumps(record, allow_nan=False))
