"""Print harmonic dimer energies, forces and extensive virials in LJ units."""

import json
from importlib.metadata import version as package_version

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
            for origin, end in ((4, "4 4 4"), (4, OBLIQUE), (11.75, "0.5 4.5 4.25")):
                values = run(sim, interaction, end, origin=origin)
                row = {
                    "lammps": version,
                    "package": package_version("lammps"),
                    "origin": origin,
                    "r0": r0,
                    "end": end,
                    "values": values,
                }
                print(json.dumps(row, allow_nan=False))
