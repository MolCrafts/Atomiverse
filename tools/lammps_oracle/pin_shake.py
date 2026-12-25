"""Print single-rank LAMMPS SHAKE references as JSON lines."""

import argparse
import json
import math
from pathlib import Path

from lammps import lammps

DIMER = (Path(__file__).parent / "inputs" / "shake" / "in.dimer").read_text()
TEMPERATURE = "temp 0.01 0.01 10 drag 0 tloop 1 tchain 3"
PRESSURE = "iso 0 0 100 ploop 1 pchain 3 mtk yes fixedpoint 0 0 0"


def replay(sim, name, geometry, fix):
    sim.commands_string(DIMER.format(**geometry, fix=fix))
    nh = fix != "nve"
    peak = (-1, 0)
    for step in range(101) if nh else (0, 10):
        if step:
            sim.command(f"run {1 if nh else 10} pre no post no")
        if sim.get_thermo("step") != step:
            raise RuntimeError("missing SHAKE sample")
        x = list(sim.gather_atoms("x", 1, 3))
        pressure = sim.extract_compute("pv", 0, 1)
        scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
        values = [
            sim.get_thermo("pe"),
            *sim.gather_atoms("f", 1, 3),
            *x,
            *(pressure[i] * scale for i in range(6)),
        ]
        record = {f"{name}/{step}": values}
        if nh:
            lo, hi = sim.extract_box()[:2]
            lengths = [hi[i] - lo[i] for i in range(3)]
            values.extend([*sim.gather_atoms("v", 1, 3), *lengths])
            distance = math.hypot(
                *(math.remainder(x[i] - x[i + 3], lengths[i]) for i in range(3))
            )
            error = abs(distance - 1.09)
            record.update(
                version=sim.version(),
                residual=error,
                images=list(sim.gather_atoms("image", 0, 3)),
                temperature=sim.get_thermo("temp"),
            )
            if step and error > peak[0]:
                peak = (error, step)
        print(json.dumps(record, allow_nan=False))
    if nh:
        print(
            json.dumps({"version": sim.version(), f"{name}/max": peak}, allow_nan=False)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nh",
        action="store_true",
        help="sample Nosé–Hoover NVT and NPT instead of NVE",
    )
    args = parser.parse_args()
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722:
            raise RuntimeError("requires LAMMPS 22 July 2025")
        for name, geometry in [
            ("shake", {"x1": 6, "x2": 6.872, "x3": 9.8, "image": 0}),
            ("shake-image", {"x1": 23.5, "x2": 0.372, "x3": 3.3, "image": 1}),
            ("shake-cross", {"x1": 23.95, "x2": 0.822, "x3": 3.75, "image": 1}),
        ]:
            if args.nh:
                replay(sim, name + "/nvt", geometry, f"nvt {TEMPERATURE}")
                replay(sim, name + "/npt", geometry, f"npt {TEMPERATURE} {PRESSURE}")
            elif name != "shake-cross":
                replay(sim, name, geometry, "nve")
