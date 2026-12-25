"""Print LAMMPS single-rank screened-pair replays and their differences."""

import json
from pathlib import Path

from lammps import lammps

CASE = Path(__file__).resolve().parent / "inputs/screened_walk"


def replay(pair, lj, coul):
    args = ["-log", "none", "-screen", "none"]
    data = CASE / "screened_walk.data"
    args.extend(["-var", "data", f'"{data}"', "-var", "pair", pair])
    args.extend(["-var", "lj", lj, "-var", "coul", coul])
    with lammps(cmdargs=args) as sim:
        if sim.version() != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {sim.version()}")
        sim.file(str(CASE / "screened_walk.in"))
        return gather(sim)


def gather(sim):
    # gather_atoms returns xyz triples in ascending atom ID order.
    pressure = sim.extract_compute("p", 0, 1)
    scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
    return {
        "energy": [sim.get_thermo(k) for k in ("evdwl", "ecoul", "elong", "pe")],
        "force": list(sim.gather_atoms("f", 1, 3)),
        "virial": [pressure[i] * scale for i in range(6)],
    }


if __name__ == "__main__":
    pins = {}
    for style in ("lj/class2/coul/long", "lj/cut/coul/long"):
        ordinary = replay(style, "1 1 1", "1 1 1")
        scaled = replay(style, "0.25 0.5 0.75", "0.875 0.625 0.375")
        pins[style] = {
            "ordinary": ordinary,
            "scaled": scaled,
            "scaled_minus_ordinary": {
                k: [x - y for x, y in zip(scaled[k], ordinary[k], strict=True)]
                for k in scaled
            },
        }
    print(json.dumps(pins, indent=2, allow_nan=False))
