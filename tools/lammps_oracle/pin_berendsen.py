"""Capture the pressure before remap and the corresponding state afterwards."""

import json
from pathlib import Path

from lammps import lammps

DECK = Path(__file__).parent / "inputs/berendsen/in.iso"


def record(sim):
    lo, hi = sim.extract_box()[:2]
    return {
        "step": int(sim.get_thermo("step")),
        "lo": lo,
        "hi": hi,
        "ids": list(sim.gather_atoms("id", 0, 1)),
        **{key: list(sim.gather_atoms(key, 1, 3)) for key in ("x", "v", "f")},
        "pe": sim.get_thermo("pe"),
        "ke": sim.get_thermo("ke"),
        "pressure": sim.extract_fix("sample", 0, 0),
    }


def pin(case, style, target, bulk, dt):
    stationary = case == "stationary"
    vx, vy, vz = (0, 0, 0) if stationary else (0.17, 0.11, 0.09)
    params = dict(
        style=style,
        target=target,
        bulk=bulk,
        dt=dt,
        vx=vx,
        vy=vy,
        vz=vz,
        x2=5 if stationary else 2.01,
    )
    args = ["-log", "none", "-screen", "none"]
    for name, value in params.items():
        args.extend(["-var", name, str(value)])
    with lammps(cmdargs=args) as sim:
        assert sim.version() == 20250722
        sim.file(str(DECK))
        sim.command("run 0 post no")
        history = [record(sim)]
        for _ in range(8):
            sim.command("run 1 pre no post no")
            history.append(record(sim))
        sim.command("clear")
        sim.file(str(DECK))
        sim.command("run 8 post no")
        assert record(sim) == history[-1]
        for row in history:
            print(
                json.dumps(
                    dict(
                        version=sim.version(),
                        case=case,
                        **params,
                        mvv2e=sim.extract_global("mvv2e"),
                        nktv2p=sim.extract_global("nktv2p"),
                        **row,
                    ),
                    allow_nan=False,
                )
            )


if __name__ == "__main__":
    pin("expand", "lj", -1, 10, 0.002)
    pin("contract", "lj", 1, 3, 0.002)
    pin("metal", "metal", 10000, 20000, 0.00002)
    pin("stationary", "lj", 0, 10, 0.002)
