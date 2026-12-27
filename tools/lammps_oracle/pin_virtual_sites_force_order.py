"""Print equilibrium TIP4P and explicit four-row wall pins in metal units."""

import json
import math
from pathlib import Path

from lammps import lammps
from pin_wall_lj import pin

deck = Path(__file__).parent / "inputs/virtual_sites_force_order/in.water"
half = math.radians(104.52 / 2)
x = 10 + 0.9572 * math.cos(half)
dy = 0.9572 * math.sin(half)
sim = lammps(cmdargs=["-screen", "none", "-log", "none"])
try:
    assert sim.version() == 20250722 and sim.has_style("fix", "efield/tip4p")
    sim.commands_string(deck.read_text().format(x=x, y1=10 + dy, y2=10 - dy))
    xyz = list(sim.gather_atoms("x", 1, 3))
    off = list(sim.gather_atoms("f", 1, 3))
    sim.commands_string("""
fix field all efield/tip4p 0.2 -0.1 0.05
fix_modify field energy yes
run 0
""")
    print(
        json.dumps(
            dict(
                version=sim.version(),
                style="efield/tip4p",
                xyz=xyz,
                off=off,
                forces=list(sim.gather_atoms("f", 1, 3)),
                pe=sim.extract_fix("field", 0, 0),
            ),
            allow_nan=False,
        )
    )
finally:
    sim.close()

parents = [xyz[i : i + 3] for i in range(0, 9, 3)]
for style in ("lj93", "lj126"):
    for face, plane in (("xlo", 6), ("xhi", 15)):
        pin(style, "weighted", [(face, plane)], parents + [[10.15, 10, 10]])
    # a=b=0.1, c=-0.3 inverse angstroms
    pin(
        style,
        "cross",
        [("zhi", 14)],
        parents + [[10 + 0.2 * (x - 10), 10, 10 + 0.6 * (x - 10) * dy]],
    )
