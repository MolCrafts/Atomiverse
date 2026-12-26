"""Extract extensive fix nve snapshots in consecutive atom ID order."""

import json
from pathlib import Path

from lammps import lammps


def snapshots(chunks):
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {sim.version()}")
        sim.file(str(Path(__file__).parent / "inputs/verlet-proof/in.verlet"))
        for count in chunks:
            if count:
                sim.command(f"run {count} pre no post no")
            yield {
                "version": sim.version(),
                "step": int(sim.get_thermo("step")),
                "ids": list(sim.gather_atoms("id", 0, 1)),
                "image": list(sim.gather_atoms("image", 0, 3)),
                **{key: list(sim.gather_atoms(key, 1, 3)) for key in ("x", "v", "f")},
                **{key: sim.get_thermo(key) for key in ("pe", "ke", "etotal", "nbuild")},
            }


if __name__ == "__main__":
    pins = list(snapshots([0] + [1] * 20))
    for chunks in ([20], [7, 13]):
        for state in snapshots(chunks):
            step = state["step"]
            if state != pins[step]:
                raise RuntimeError(f"Schedule {chunks} differs at step {step}")
    for state in pins:
        print(json.dumps(state, allow_nan=False))
