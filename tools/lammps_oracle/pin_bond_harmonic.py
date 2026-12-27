"""Print harmonic dimer energies, forces and extensive virials in LJ units."""

import json

from lammps import lammps
from pin_radial import OBLIQUE, run

if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        version = sim.version()
        if version != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {version}")
        for r0 in (0, 1.2):
            interaction = (
                "pair_style zero 3\npair_coeff * *\nbond_style harmonic\n"
                f"bond_coeff 1 3 {r0}\ncreate_bonds single/bond 1 1 2"
            )
            for end in ("4 4 4", OBLIQUE):
                values = run(sim, interaction, end)
                row = {"lammps": version, "r0": r0, "end": end, "values": values}
                print(json.dumps(row, allow_nan=False))
