"""Print single-rank LAMMPS wall/lj1043 energies and tag-ordered forces."""

import json
from pathlib import Path

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/steele/in.wall").read_text()


def cases():
    yield "argon", "zlo", 0, [[10, 10, 4]]
    for axis, dim in enumerate("xyz"):
        for side, plane, direction in (("lo", 4, 1), ("hi", 28, -1)):
            face = dim + side
            slab = []
            for name, distance in (
                ("repulsive", 3),
                ("attractive", 5),
                ("inside", 11.9999),
                ("cut", 12),
                ("outside", 12.25),
            ):
                xyz = [10, 10, 10]
                xyz[axis] = plane + direction * distance
                yield f"{face}/{name}", face, plane, [xyz]
                slab.append(xyz)
            yield f"{face}/slab", face, plane, slab
    yield "on", "zlo", 4, [[10, 10, 4]]
    yield "behind", "zlo", 4, [[10, 10, 3]]


if __name__ == "__main__":
    sim = lammps(cmdargs=["-log", "none", "-screen", "none"])
    try:
        if sim.version() != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {sim.version()}")
        for name, face, plane, xyz in cases():
            atoms = "\n".join(
                f"create_atoms 1 single {x} {y} {z} units box" for x, y, z in xyz
            )
            wall = {
                "face": face,
                "plane": plane,
                "epsilon": 0.010338,
                "sigma": 3.4,
                "cutoff": 12,
            }
            sim.commands_string(DECK.format(atoms=atoms, **wall))
            print(
                json.dumps(
                    dict(
                        version=sim.version(),
                        case=name,
                        **wall,
                        xyz=xyz,
                        pe=sim.get_thermo("pe"),
                        forces=list(sim.gather_atoms("f", 1, 3)),
                    ),
                    allow_nan=False,
                )
            )
    finally:
        sim.close()
