"""Print LAMMPS spring/couple observations in atom ID order."""

import json
from pathlib import Path

from lammps import lammps

deck = (Path(__file__).parent / "inputs/spring-couple/in.spring-couple").read_text()
with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
    assert sim.version() == 20250722
    for case, r0 in (("extension", 1), ("compression", 9)):
        sim.commands_string(deck.format(r0=r0))
        for steps in (0, 1, 1):
            sim.command(f"run {steps}")
            print(
                json.dumps(
                    dict(
                        version=sim.version(),
                        case=case,
                        r0=r0,
                        step=int(sim.get_thermo("step")),
                        spring=sim.extract_fix("couple", 0, 0),
                        vector=[sim.extract_fix("couple", 0, 1, i) for i in range(4)],
                        pe=sim.get_thermo("pe"),
                        force=list(sim.gather_atoms("f", 1, 3)),
                        x=list(sim.gather_atoms("x", 1, 3)),
                    )
                )
            )
