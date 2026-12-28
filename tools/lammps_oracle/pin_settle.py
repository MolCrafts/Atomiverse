"""Print two-rank LAMMPS RATTLE water snapshots in tag order."""

import argparse
import json
import math
import tempfile
from pathlib import Path

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/settle/in.water").read_text()


def water(first, x, spin):
    """Prepare a rigid velocity field V + omega cross (r - r_O)."""
    half = math.radians(104.52 / 2)
    dx, dy = 0.9572 * math.sin(half), -0.9572 * math.cos(half)
    commands = []
    for i, (a, b) in enumerate([(0, 0), (-dx, dy), (dx, dy)], first):
        image, pos = divmod(x + a, 24)
        commands.extend(
            [
                f"create_atoms {1 if i == first else 2} single {pos} {8 + b} 9",
                f"set atom {i} image {int(image)} 0 0",
                f"set atom {i} mol {first}",
                f"set atom {i} vx {0.012 - spin * b} vy {0.014 + spin * a} "
                f"vz {0.016 + spin * (0.5 * b - 0.3 * a)}",
            ]
        )
    return "\n".join(commands + topology(first))


def topology(first):
    return [
        f"create_bonds single/bond 1 {first} {first + 1}",
        f"create_bonds single/bond 1 {first} {first + 2}",
        f"create_bonds single/angle 1 {first + 1} {first} {first + 2}",
    ]


def oblique(first, origin, h):
    import numpy as np

    half = 0.9572 * math.sin(math.radians(52.26))
    axis = np.array([1.0, 2.0, 2.0]) / 3
    top = np.array([2.0, 1.0, -2.0]) / 3 * math.sqrt(0.9572**2 - half**2)
    triangle = np.array([top, -axis * half, axis * half])
    velocity = [0.002, -0.001, 0.0015] + np.cross(
        1e-11 * (triangle[h] - top) / 0.9572, triangle - top
    )
    commands = []
    for i, ((x, y, z), (vx, vy, vz)) in enumerate(
        zip(origin + triangle, velocity, strict=True), first
    ):
        image, x = divmod(x, 24)
        commands.extend(
            [
                f"create_atoms {1 if i == first else 2} single {x} {y} {z}",
                f"set atom {i} image {int(image)} 0 0",
                f"set atom {i} mol {first}",
                f"set atom {i} vx {vx} vy {vy} vz {vz}",
            ]
        )
    return "\n".join(commands + topology(first))


def replay(name, waters, tolerance):
    records = []
    with tempfile.NamedTemporaryFile() as screen:
        sim = lammps(cmdargs=["-log", "none", "-screen", screen.name])
        try:
            assert sim.version() == 20250722
            rank = sim.extract_setting("world_rank")
            sim.commands_string(DECK.format(waters=waters, tolerance=tolerance))
            for count in (0, 1, 9) if name.startswith("slow") else (0, 1, 9, 90):
                if count:
                    sim.command(f"run {count} pre no post no")
                records.append(
                    dict(
                        version=sim.version(),
                        case=name,
                        step=int(sim.get_thermo("step")),
                        x=list(sim.gather_atoms("x", 1, 3)),
                        image=list(sim.gather_atoms("image", 0, 3)),
                        v=list(sim.gather_atoms("v", 1, 3)),
                    )
                )
            if name.startswith("slow"):
                sim.commands_string("""unfix constraint
compute pairpressure all pressure NULL pair
thermo_style custom step pe c_pairpressure[1] c_pairpressure[2] c_pairpressure[3] c_pairpressure[4] c_pairpressure[5] c_pairpressure[6]
run 0 post no""")
                pressure = sim.extract_compute("pairpressure", 0, 1)
                records[-1].update(
                    pe=sim.get_thermo("pe"),
                    force=list(sim.gather_atoms("f", 1, 3)),
                    virial=[pressure[i] * 24**3 / 68568.415 for i in range(6)],
                )
        finally:
            sim.close()
        for line in screen.read().decode().splitlines():
            if "WARNING" in line and ("SHAKE" in line or "RATTLE" in line):
                raise RuntimeError(line)
    return records if rank == 0 else []


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slow-oh", action="store_true")
    cases = {
        "rotation": water(1, 8, 0.006),
        "translation": water(1, 8, 0),
        "periodic": water(1, 23.6, 0.006),
        "pair": water(1, 8, 0.006) + "\n" + water(4, 11.5, -0.004),
    }
    if parser.parse_args().slow_oh:
        cases = {f"slow_oh{h}": oblique(1, [23.6, 8, 9], h) for h in (1, 2)}
        cases["slow_pair"] = (
            oblique(1, [8, 8, 9], 1) + "\n" + oblique(4, [11.5, 8.8, 9.6], 2)
        )
    for name, waters in cases.items():
        for sample, check in zip(
            replay(name, waters, 1e-14), replay(name, waters, 1e-15), strict=True
        ):
            assert sample["image"] == check["image"]
            if "pe" in sample:
                assert math.isclose(sample["pe"], check["pe"], rel_tol=1e-9)
            for key in ("x", "v", "force", "virial") if "pe" in sample else ("x", "v"):
                assert all(
                    math.isclose(a, b, rel_tol=1e-9)
                    for a, b in zip(sample[key], check[key], strict=True)
                )
            print(json.dumps(sample, allow_nan=False))
