"""Print harmonic chain observables with each type at coincidence in turn."""

import json
from importlib.metadata import version as package_version

from lammps import lammps
from pin_radial import INPUT, run

if __name__ == "__main__":
    deck = (INPUT / "in.harmonic-chain").read_text()
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        version = sim.version()
        if version != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {version}")
        for first, second in ((1, 2), (2, 1)):
            bonds = f"create_bonds single/bond {first} 1 2\ncreate_bonds single/bond {second} 2 3"
            row = {
                "lammps": version,
                "package": package_version("lammps"),
                "types": [first, second],
                "values": run(sim, bonds, deck=deck),
            }
            print(json.dumps(row, allow_nan=False))
