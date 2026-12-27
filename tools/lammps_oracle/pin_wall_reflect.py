"""Print LAMMPS wall/reflect states in consecutive atom ID order."""

import json
from importlib.metadata import version
from pathlib import Path

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/wall-reflect/in.wall").read_text()
FACES = {a + s: c for a in "xyz" for s, c in (("lo", -1), ("hi", 1))}
ROWS = [
    (-0.875, 0.875, 0.875, -1, 1, 1),
    (0.875, -0.875, 0, 1, -1, 0.25),
    (0, 0, -0.875, 0, 0, -1),
    (0.75, 0, 0, 1, 0, 0),
    (0, 0, 0, 0, 0, 0),
    (-1, 0, 0, 0, 0.5, 0),
]


def pin(name, faces, runs, boundary="f f f"):
    atoms = []
    for i, (x, y, z, vx, vy, vz) in enumerate(ROWS, 1):
        atoms.extend(
            [
                f"create_atoms 1 single {x} {y} {z} units box",
                f"set atom {i} vx {vx} vy {vy} vz {vz}",
            ]
        )
    sim = lammps(cmdargs=["-log", "none", "-screen", "none"])
    try:
        assert sim.version() == 20250722
        result = dict(
            version=sim.version(),
            package=version("lammps"),
            case=name,
            faces=faces,
            boundary=boundary,
            states=[],
        )
        try:
            sim.commands_string(
                DECK.format(
                    boundary=boundary,
                    atoms="\n".join(atoms),
                    faces=" ".join(f"{k} {v}" for k, v in faces.items()),
                )
            )
            for n in runs:
                sim.command(f"run {n}")
                x, v = (sim.gather_atoms(k, 1, 3) for k in ("x", "v"))
                result["states"].append(
                    dict(
                        step=int(sim.get_thermo("step")),
                        atoms={
                            i + 1: x[3 * i : 3 * i + 3] + v[3 * i : 3 * i + 3]
                            for i in range(len(ROWS))
                        },
                    )
                )
        except Exception as exc:
            if "p" not in boundary or "periodic" not in str(exc):
                raise
            result["error"] = str(exc).splitlines()[0]
        assert ("error" in result) == ("p" in boundary)
        print(json.dumps(result))
    finally:
        sim.close()


if __name__ == "__main__":
    for face, pos in FACES.items():
        pin(face, {face: pos}, [0, 1, 1])
    pin("split", FACES, [0, 1, 1, 7, 8])
    pin("whole", FACES, [0, 17])
    for i, axis in enumerate("xyz"):
        boundary = ["f"] * 3
        boundary[i] = "p"
        pin("periodic-" + axis, {axis + "lo": -1}, [0], " ".join(boundary))
