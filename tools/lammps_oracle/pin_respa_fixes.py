"""Print LAMMPS rRESPA pins, or save free-particle force and velocity samples."""

import argparse
import json
from itertools import product
from pathlib import Path

from lammps import lammps

INPUTS = Path(__file__).parent / "inputs" / "respa-fixes"


STEPS = (0, 1, 3, 7, 12)


def deterministic(sim):
    deck = (INPUTS / "in.drag").read_text()
    for loops, drag, field in product(["4", "2 3"], [False, True], [False, True]):
        outer = len(loops.split()) + 1
        for step in STEPS:
            sim.commands_string(
                deck.format(
                    step=step,
                    schedule=f"{outer} {loops}",
                    bond=1 if step else outer,
                    pair=2 if step else outer,
                    field="fix E all efield 0.3 -0.1 0.2\nfix_modify E energy yes virial no"
                    if field
                    else "",
                    drag="fix drag all langevin 0 0 20 1327" if drag else "",
                )
            )
            pressure = sim.extract_compute("pv", 0, 1)
            scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
            print(
                json.dumps(
                    dict(
                        loops=list(map(int, loops.split())),
                        drag=drag,
                        field=field,
                        step=step,
                        energy=sim.get_thermo("pe"),
                        kinetic=sim.get_thermo("ke"),
                        stress=[pressure[i] * scale for i in range(6)],
                        **{key: list(sim.gather_atoms(key, 1, 3)) for key in "xvf"},
                    ),
                    allow_nan=False,
                )
            )


def ramps(sim, path):
    import numpy as np

    deck = (INPUTS / "in.ramp").read_text()
    samples = np.empty((2, 8, 4, 2, 4096, 3))
    for i, schedule in enumerate(("2 4", "3 2 3")):
        for seed in range(8):
            for n, step in enumerate((0, 1, 2, 12)):
                sim.commands_string(
                    deck.format(step=step, schedule=schedule, seed=12345 + seed)
                )
                for a, key in enumerate("fv"):
                    samples[i, seed, n, a] = np.ctypeslib.as_array(
                        sim.gather_atoms(key, 1, 3)
                    ).reshape(4096, 3)
    np.save(path, samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ramps", type=Path, help="write raw free-particle samples (.npy)"
    )
    args = parser.parse_args()
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722
        if args.ramps:
            ramps(sim, args.ramps)
        else:
            deterministic(sim)
