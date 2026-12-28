"""Print two ID-ordered checkpoints per LAMMPS aveforce trajectory."""

import json

from lammps import lammps
from pin_force_projection import DECK

MIXED = (0, None, -0.125)
CASES = (
    ("control", None, None),
    ("selected", 1, MIXED),
    ("selected", 1, (None, None, None)),
    ("second", 2, MIXED),
    ("empty", 4, MIXED),
    ("all", None, MIXED),
)

if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use LAMMPS 20250722 on one rank")
        for group, type_id, offsets in CASES:
            commands = []
            if group == "empty":
                commands.append("group empty empty")
            if group == "all":
                # Give the internal pair forces a nonzero external resultant.
                commands.extend(
                    ["fix g all gravity 0.25 vector 1 2 2", "fix_modify g energy yes"]
                )
            if offsets:
                args = " ".join("NULL" if x is None else str(x) for x in offsets)
                commands.append(f"fix avg {group} aveforce {args}")
            sim.commands_string(DECK.format(projection="\n".join(commands)))
            for step in range(2):
                if step:
                    sim.command("run 1 pre no post no")
                p = sim.extract_compute("p", 0, 1)
                record = {
                    "version": sim.version(),
                    "group": group,
                    "type_id": type_id,
                    "offsets": offsets,
                    "step": int(sim.get_thermo("step")),
                    "dt": sim.extract_global("dt"),
                    "tags": list(sim.gather_atoms("id", 0, 1)),
                    "types": list(sim.gather_atoms("type", 0, 1)),
                    "masses": [sim.extract_atom("mass")[i] for i in range(1, 4)],
                    "pe": sim.get_thermo("pe"),
                    "virial": [p[i] * sim.get_thermo("vol") for i in range(6)],
                    **{key: list(sim.gather_atoms(key, 1, 3)) for key in "xvf"},
                }
                if offsets:
                    record["original"] = [
                        sim.extract_fix("avg", 0, 1, i) for i in range(3)
                    ]
                print(json.dumps(record, allow_nan=False))
