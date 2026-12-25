"""Print single-rank LAMMPS SHAKE references as JSON lines."""

import json
from pathlib import Path

from lammps import lammps

DIMER = (Path(__file__).parent / "inputs" / "shake" / "in.dimer").read_text()


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722
        for name, x1, x2, x3, image in [
            ("shake", 6, 6.872, 9.8, 0),
            ("shake-image", 23.5, 0.372, 3.3, 1),
        ]:
            sim.commands_string(DIMER.format(x1=x1, x2=x2, x3=x3, image=image))
            for step in (0, 10):
                if step:
                    sim.command(f"run {step} pre no post no")
                pressure = sim.extract_compute("pv", 0, 1)
                scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
                values = [
                    sim.get_thermo("pe"),
                    *sim.gather_atoms("f", 1, 3),
                    *sim.gather_atoms("x", 1, 3),
                    *(pressure[i] * scale for i in range(6)),
                ]
                print(json.dumps({f"{name}/{step}": values}, allow_nan=False))
