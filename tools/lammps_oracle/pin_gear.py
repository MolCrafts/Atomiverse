"""Print LAMMPS run-zero measurements at fixed Gear snapshot coordinates."""

import json
from pathlib import Path

from lammps import lammps

INPUT = Path(__file__).resolve().parent / "inputs/gear"


def measure(sim, snapshot, drive):
    sim.file(str(INPUT / "in.snapshot"))
    for tag, (x, y, z) in enumerate(snapshot["positions"], 1):
        species = 1 if tag % 2 else 2
        sim.command(f"create_atoms {species} single {x} {y} {z} units box")
        sim.command(f"set atom {tag} charge {0.8 if species == 1 else -0.7}")
    if snapshot.get("crossed"):
        sim.command("set atom 1 image 1 0 0")
    if snapshot["case"] in ("field", "eight"):
        sim.commands_string("pair_style zero 3\npair_coeff * *")
    else:
        sim.file(str(INPUT / "in.born"))
    if drive:
        sim.file(str(INPUT / "in.field"))
    sim.file(str(INPUT / "in.measure"))
    pressure = sim.extract_compute("pv", 0, 1)
    scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
    return {
        "energy": sim.get_thermo("pe"),
        "force": list(sim.gather_atoms("f", 1, 3)),
        "virial": [pressure[i] * scale for i in range(6)],
    }


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {sim.version()}")
        for line in (INPUT / "snapshots.jsonl").read_text().splitlines():
            snapshot = json.loads(line)
            name = snapshot["case"]
            row = {k: snapshot[k] for k in ("case", "step", "phase")}
            row["version"] = sim.version()
            row.update(measure(sim, snapshot, name != "free"))
            if name in ("config", "negative", "hot"):
                row["internal"] = measure(sim, snapshot, False)["force"]
            print(json.dumps(row, allow_nan=False))
