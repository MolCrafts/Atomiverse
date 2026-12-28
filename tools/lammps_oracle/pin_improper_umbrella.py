"""Print ordered LAMMPS umbrella pins in metal units."""

import json
from pathlib import Path

from lammps import lammps
from pin_charmm_public_proof import OBLIQUE, fields, run

deck = (Path(__file__).parent / "inputs/in.umbrella").read_text()
params = [[1.5, 0], [2.25, 37]]
negative = OBLIQUE[:3] + [(2.75, 3.5, 3.25)]
cases = [
    ("positive", OBLIQUE, [1]),
    ("negative", negative, [2]),
    ("planar", [(4, 4, 4), (5, 4, 4), (4, 5, 4), (3, 3, 4)], [1]),
    ("reflected", [(x, y, 8 - z) for x, y, z in OBLIQUE], [2]),
    ("periodic", [((x - 5) % 40, y, z) for x, y, z in negative], [1]),
    ("mixed", OBLIQUE + [(x + 10, y, z) for x, y, z in negative], [1, 2]),
]
with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
    assert sim.version() == 20250722 and sim.has_style("improper", "umbrella")
    for name, xyz, types in cases:
        tuples = [[t, *range(4 * i + 1, 4 * i + 5)] for i, t in enumerate(types)]
        commands = [f"improper_coeff {i} {fields(p)}" for i, p in enumerate(params, 1)]
        commands.extend(f"create_bonds single/improper {fields(row)}" for row in tuples)
        row = run(sim, "umbrella-" + name, xyz, params, "\n".join(commands), deck=deck)
        row.update(impropers=tuples, eimp=sim.get_thermo("eimp"))
        print(json.dumps(row))
