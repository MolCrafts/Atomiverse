"""Print tag-ordered LAMMPS linear motion and reaction forces as JSON lines."""

import json
from pathlib import Path

from lammps import lammps


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722:
            raise RuntimeError("Expected LAMMPS 20250722")
        for name in ("linear", "split", "rebuild", "cross"):
            steps = (10,) if name == "linear" else (0, 1, 3, 6, 10)
            deck = "in.cross" if name == "cross" else "in.linear"
            sim.file(str(Path(__file__).parent / "inputs/move" / deck))
            if name == "rebuild":
                sim.command("neigh_modify every 1 delay 0 check no")
            previous = 0
            for step in steps:
                if step:
                    sim.command(f"run {step - previous} post no")
                previous = step
                pressure = sim.extract_compute("pv", 0, 1)
                scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
                values = [
                    sim.get_thermo("pe"),
                    *sim.gather_atoms("f", 1, 3),
                    *sim.gather_atoms("x", 1, 3),
                    *sim.gather_atoms("image", 0, 3),
                    *sim.gather_atoms("v", 1, 3),
                    *(pressure[i] * scale for i in range(6)),
                    *(sim.extract_fix("projection", 0, 1, i) for i in range(3)),
                ]
                record = {"LAMMPS": sim.version(), f"{name}/{step}": values}
                print(json.dumps(record, allow_nan=False))
