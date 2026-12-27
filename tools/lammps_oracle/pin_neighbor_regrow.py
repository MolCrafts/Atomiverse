"""Two approaching liquid-density LJ slabs. Emit states in increasing tag order."""

import json
from itertools import product

from lammps import lammps
from pin_radial import observables

with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
    assert sim.version() == 20250722
    sim.commands_string("""
units lj
atom_style atomic
region box block 0 24 0 24 0 24
create_box 1 box
mass 1 1
""")
    for side, i, j, k in product(range(2), range(2), range(4), range(4)):
        x = (13.5 if side else 9.4) + i * 1.08 + 0.003 * j
        y = 3.2 + j * 1.09 + 0.004 * k + 0.021 * side
        z = 3.7 + k * 1.07 + 0.005 * i + 0.014 * side
        sim.command(f"create_atoms 1 single {x} {y} {z} units box")
    sim.commands_string("""
group left id 1:32
group right id 33:64
velocity left set 10 0.1 -0.2 units box
velocity right set -10 -0.3 0.15 units box
pair_style lj/cut 2.5
pair_coeff 1 1 1 1
pair_modify shift yes
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
fix integrate all nve
timestep 0.01
compute pv all pressure NULL virial
thermo_style custom step pe vol c_pv[1] c_pv[2] c_pv[3] c_pv[4] c_pv[5] c_pv[6]
thermo_modify norm no
run 0 post no
""")
    for step in range(5):
        if step:
            sim.command("run 1 pre no post no")
        values = observables(sim)
        print(
            json.dumps(
                dict(
                    version=sim.version(),
                    step=step,
                    energy=values[0],
                    x=list(sim.gather_atoms("x", 1, 3)),
                    v=list(sim.gather_atoms("v", 1, 3)),
                    f=values[1:-6],
                    virial=values[-6:],
                ),
                allow_nan=False,
            )
        )
