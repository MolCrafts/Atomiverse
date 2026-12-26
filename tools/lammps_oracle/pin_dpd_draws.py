"""Dump the thermal DPD dimer forces at fixed geometry through step 65536."""

import sys

from lammps import lammps
from pin_dpd import CASES, DIMER

if __name__ == "__main__":
    _, output = sys.argv
    _, x, end, kind, temperature, gamma = next(case for case in CASES if case[0] == "thermal")
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Requires one rank of LAMMPS 20250722")
        sim.commands_string(
            DIMER.format(x=x, end=end, kind=kind, temperature=temperature, gamma=gamma)
        )
        sim.command(f'dump vals all custom 1 "{output}" id fx fy fz')
        sim.command("dump_modify vals sort id format float %.17g")
        sim.command("thermo 65536")
        sim.command("run 65536 post no")
