"""Print single-rank LAMMPS cosine/squared answers in metal units."""

import json

from lammps import lammps
from pin_charmm_public_proof import OBLIQUE, SINGLE, bonded, run

# Each central atom owns one angle. The chain needs two coefficient rows.
CHAIN = SINGLE.replace("angle/types 1", "angle/types 2").replace(
    "extra/angle/per/atom 1", "extra/angle/per/atom 2"
)


def pins(sim):
    for name, positions, theta in [
        ("acute", [*OBLIQUE[:2], (4.4, 5.1, 3.6)], 105),
        ("obtuse", [*OBLIQUE[:2], (5.9, 4.3, 5.3)], 70),
        ("crossing", [(39.5, 4, 4), (0.25, 4.5, 4.25), (1.5, 5, 3)], 113),
        ("equilibrium", [(5, 4, 4), (4, 4, 4), (6, 4, 4)], 0),
        ("parallel", [(5, 4, 4), (4, 4, 4), (6, 4, 4)], 105),
        ("antiparallel", [(5, 4, 4), (4, 4, 4), (2, 4, 4)], 105),
        ("near-parallel", [(5, 4, 4), (4, 4, 4), (6, 4.001, 4)], 105),
        ("near-antiparallel", [(5, 4, 4), (4, 4, 4), (2, 4.001, 4)], 105),
    ]:
        yield bonded(sim, f"cosine/squared-{name}", "angle", positions, [0.73, theta])
    yield run(
        sim,
        "cosine/squared-chain",
        OBLIQUE,
        [[0.73, 105], [1.21, 80]],
        """pair_style zero 8
pair_coeff * *
angle_style cosine/squared
angle_coeff 1 0.73 105
angle_coeff 2 1.21 80
create_bonds single/angle 1 1 2 3
create_bonds single/angle 2 2 3 4""",
        deck=CHAIN,
    )


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use LAMMPS 20250722 on one rank")
        for record in pins(sim):
            print(json.dumps(record, allow_nan=False))
