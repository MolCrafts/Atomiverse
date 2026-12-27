"""Print metal ZBL energies, tag-ordered forces and pair virials."""

import json
import random
from itertools import product
from pathlib import Path

from lammps import lammps
from pin_radial import run

DECK = (Path(__file__).parent / "inputs/zbl/in.zbl").read_text()


def pin(sim, name, atoms):
    commands = "\n".join(
        f"create_atoms {1 if z == 8 else 2} single {x} {y} {w}" for z, x, y, w in atoms
    )
    values = run(sim, commands, units="metal", deck=DECK)
    print(
        json.dumps(
            {"version": sim.version(), "case": name, "atoms": atoms, "values": values},
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722 and sim.has_style("pair", "zbl")
        pin(sim, "oblique", [[8, 4, 4, 4], [14, 4.75, 4.5, 4.25]])
        pin(sim, "reverse", [[14, 4, 4, 4], [8, 4.75, 4.5, 4.25]])
        pin(sim, "image", [[8, 11.75, 4, 4], [14, 0.5, 4.5, 4.25]])
        for r in (
            0.95,
            0.99,
            1,
            1.01,
            1.05,
            2.9,
            2.95,
            2.99,
            2.999,
            2.9999,
            3,
            3.05,
            3.1,
        ):
            pin(sim, f"r={r}", [[8, 4, 4, 4], [14, 4 + r, 4, 4]])
        rng = random.Random(31)
        pin(
            sim,
            "bulk",
            [
                [
                    rng.choice([8, 14]),
                    *(1 + 2 * i + rng.uniform(-0.2, 0.2) for i in site),
                ]
                for site in product(range(6), repeat=3)
            ],
        )
