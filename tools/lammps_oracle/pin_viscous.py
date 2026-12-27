"""Print unnormalised LAMMPS Verlet checkpoints in atom ID order."""

import json
from pathlib import Path

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/viscous/in.viscous").read_text()


def pins(sim):
    for case in ("drag", "lj-drag", "lj-control"):
        drag = case != "lj-control"
        sim.commands_string(
            DECK.format(
                interaction="pair_style zero 2.5\npair_coeff * *"
                if case == "drag"
                else "pair_style lj/cut 2.5\npair_coeff * * 1 1",
                drag="fix damp all viscous 0.4 scale 2 2 scale 2 1.5 scale 3 0"
                if drag
                else "",
            )
        )
        for step in range(5):
            if step:
                sim.command("run 1 pre no post no")
            p = sim.extract_compute("p", 0, 1)
            yield {
                "version": sim.version(),
                "case": case,
                "units": "lj",
                "dt": sim.extract_global("dt"),
                "step": int(sim.get_thermo("step")),
                "types": list(sim.gather_atoms("type", 0, 1)),
                "masses": [sim.extract_atom("mass")[i] for i in range(1, 4)],
                "gamma": 0.4 if drag else None,
                "scales": {2: 1.5, 3: 0} if drag else {},
                "pe": sim.get_thermo("pe"),
                "virial": [p[i] * sim.get_thermo("vol") for i in range(6)],
                **{key: list(sim.gather_atoms(key, 1, 3)) for key in "xvf"},
            }


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Use LAMMPS 20250722 on one rank")
        for record in pins(sim):
            print(json.dumps(record, allow_nan=False))
