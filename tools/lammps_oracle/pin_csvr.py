"""Emit one LAMMPS 20250722 post-rescaling kinetic energy series per seed."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DECK = Path(__file__).parent / "inputs/csvr/in.equilibrium"
STEPS = range(300, 13001, 100)
BLOCKS = 64
TEMPERATURE = 1.0
DAMPING = 0.010


def initial(case):
    positions = np.array(
        [
            [x, y, z]
            for x in (2.0, 6.0, 10.0, 14.0)
            for y in (4.0, 12.0)
            for z in (4.0, 12.0)
        ]
    )
    pairs = np.array(
        [[1.0, 0.3, -0.1], [0.2, 1.0, 0.5], [-0.4, 0.6, 1.0], [0.7, -0.8, 0.9]]
    )
    velocities = np.tile(np.stack((pairs, -pairs), axis=1).reshape(8, 3), (2, 1))
    if case == "B":
        velocities[8:] += [0.5, -0.25, 0.125]
    return positions, velocities, np.repeat([1, 2], 8)


def bath(case, seed):
    settings = f"{TEMPERATURE} {TEMPERATURE} {DAMPING} {seed}"
    if case == "A":
        return f"fix bath all temp/csvr {settings}"
    return f"""group hot type 2
compute hotT hot temp/com
fix bath hot temp/csvr {settings}
fix_modify bath temp hotT"""


def pin(case, seed):
    from lammps import lammps

    x, v, types = initial(case)
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if (
            sim.version() != 20250722
            or sim.extract_setting("world_size") != 1
            or not sim.has_style("fix", "temp/csvr")
        ):
            raise RuntimeError("requires single-rank LAMMPS 20250722 with temp/csvr")
        sim.commands_string(DECK.read_text())
        if sim.create_atoms(16, None, types.tolist(), x.ravel(), v.ravel()) != 16:
            raise RuntimeError("incomplete initial state")
        # Sample a separate compute after end_of_step, never the bath's cached T.
        measure = "all temp" if case == "A" else "hot temp/com"
        sim.commands_string(f"""fix integrate all nve
{bath(case, seed)}
compute sample {measure}
variable K equal 0.5*(c_sample[1]+c_sample[2]+c_sample[3])
run 200 post no""")
        energy = []
        for step in STEPS:
            sim.command("run 100 pre no post no")
            if sim.get_thermo("step") != step:
                raise RuntimeError("missing CSVR sample")
            energy.append(sim.extract_variable("K"))
        return dict(
            version=sim.version(), case=case, seed=seed, steps=list(STEPS), K=energy
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=16) as pool:
        jobs = [
            pool.submit(pin, case, start + b)
            for case, start in (("A", 10001), ("B", 20001))
            for b in range(BLOCKS)
        ]
        for job in jobs:
            print(json.dumps(job.result(), allow_nan=False))
