"""Emit tag-ordered constant setforce checkpoints from LAMMPS 22 Jul 2025."""

import json
from pathlib import Path

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/setforce/in.setforce").read_text()
CASES = (
    (1, None),
    (1, (None, 0.2, -0.1)),
    (1, (0, None, -0.1)),
    (2, (0.3, -0.2, None)),
    (1, (None, None, None)),
    (1, (0, 0, 0)),
    (4, (1, 2, 3)),
)


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use LAMMPS 20250722 on one rank")
        for type_id, force in CASES:
            replacement = ""
            if force:
                args = " ".join("NULL" if a is None else str(a) for a in force)
                replacement = f"fix hold selected setforce {args}"
            sim.commands_string(DECK.format(type_id=type_id, replacement=replacement))
            for step in range(3):
                if step:
                    sim.command("run 1 pre no post no")
                p = sim.extract_compute("p", 0, 1)
                record = dict(
                    version=sim.version(),
                    force=force,
                    type_id=type_id,
                    units="lj",
                    dt=sim.extract_global("dt"),
                    step=int(sim.get_thermo("step")),
                    tags=list(sim.gather_atoms("id", 0, 1)),
                    types=list(sim.gather_atoms("type", 0, 1)),
                    masses=[sim.extract_atom("mass")[i] for i in range(1, 5)],
                    pe=sim.get_thermo("pe"),
                    virial=[p[i] * sim.get_thermo("vol") for i in range(6)],
                    **{key: list(sim.gather_atoms(key, 1, 3)) for key in "xvf"},
                )
                if force:
                    record["original_force"] = [
                        sim.extract_fix("hold", 0, 1, i) for i in range(3)
                    ]
                print(json.dumps(record, allow_nan=False))
