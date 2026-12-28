"""Print LAMMPS cvel tether observations in atom ID order."""

import json
from pathlib import Path

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/smd-cvel/in.smd-cvel").read_text()


def pins(sim):
    for group, speed, y in (("all", 0.4, "3"), ("selected", -0.6, "NULL")):
        commands = DECK.format(
            group=group,
            speed=speed,
            y=y,
            dy="0" if y == "NULL" else "(c_center[2]-3)^2",
        )
        sim.commands_string(commands)
        sim.command("run 6 post no")
        final = list(sim.gather_atoms("x", 1, 3))
        sim.commands_string(commands)
        for n in (0, 2, 4):
            sim.command(f"run {n} pre {'yes' if n == 0 else 'no'} post no")
            record = {
                "version": sim.version(),
                "group": group,
                "speed": speed,
                "step": int(sim.get_thermo("step")),
                "vector": [sim.extract_fix("pull", 0, 1, i) for i in range(7)],
                "com": list(sim.extract_compute("center", 0, 1)[:3]),
                "pressure": list(sim.extract_compute("p", 0, 1)[:6]),
                "energy": sim.extract_variable("U"),
                "check": sim.extract_variable("check"),
                "image": list(sim.gather_atoms("image", 0, 3)),
            }
            for key in ("x", "v", "f"):
                record[key] = list(sim.gather_atoms(key, 1, 3))
            yield record
        assert record["x"] == final


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722 and sim.extract_setting("world_size") == 1
        assert sim.has_style("fix", "smd")
        for record in pins(sim):
            print(json.dumps(record, allow_nan=False))
