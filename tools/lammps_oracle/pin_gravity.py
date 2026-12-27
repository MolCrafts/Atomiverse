"""Extract all-atom vector gravity snapshots from LAMMPS stable_22Jul2025."""

import json
from pathlib import Path

from lammps import lammps

deck = (Path(__file__).parent / "inputs/gravity/in.gravity").read_text()
sim = lammps(cmdargs=["-screen", "none", "-log", "none"])
assert sim.version() == 20250722
for case, units, g, direction, runs in [
    ("axial", "lj", 0.25, (0, 0, -2), [0]),
    ("metal", "metal", 0.25, (3, -4, 0), [0]),
    ("scaled", "lj", 0.25, (30, -40, 0), [0]),
    ("zero", "lj", 0, (3, -4, 0), [0]),
    ("additive", "lj", 0.25, (3, -4, 0), [0]),
    ("continuous", "lj", 0.25, (3, -4, 0), [0, 4]),
    ("split", "lj", 0.25, (3, -4, 0), [0, 1, 3]),
]:
    extra = (
        "fix second all gravity 0.125 vector 0 0 1\nfix_modify second energy yes"
        if case == "additive"
        else ""
    )
    dx, dy, dz = direction
    sim.command("clear")
    sim.commands_string(deck.format(units=units, g=g, dx=dx, dy=dy, dz=dz, extra=extra))
    for steps in runs:
        sim.command(f"run {steps}")
        mass = sim.extract_atom("mass")
        print(
            json.dumps(
                dict(
                    version=sim.version(),
                    case=case,
                    units=units,
                    g=g,
                    direction=direction,
                    steps=steps,
                    step=int(sim.get_thermo("step")),
                    tags=list(sim.gather_atoms("id", 0, 1)),
                    mass=[mass[i] for i in sim.gather_atoms("type", 0, 1)],
                    image=list(sim.gather_atoms("image", 0, 3)),
                    x=list(sim.gather_atoms("x", 1, 3)),
                    v=list(sim.gather_atoms("v", 1, 3)),
                    force=list(sim.gather_atoms("f", 1, 3)),
                    gravity=sim.extract_fix("grav", 0, 0),
                    pe=sim.get_thermo("pe"),
                )
            )
        )
sim.close()
