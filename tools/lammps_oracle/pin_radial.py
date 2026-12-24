"""Print single-rank LAMMPS reduced-unit dimer pins in atom ID order."""

import json
from pathlib import Path

from lammps import lammps

deck = Path(__file__).parent / "inputs/radial/in.dimer"
for name, style, coeff in [
    ("wca", "lj/cut 1.122462048309373", "1 1"),
    ("yukawa", "yukawa 0.8 3", "2"),
    ("morse", "morse 3", "1.5 2 1.1"),
]:
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722:
            raise RuntimeError(f"Unexpected LAMMPS version {sim.version()}")
        sim.command(f'variable style string "{style}"')
        sim.command(f'variable coeff string "{coeff}"')
        sim.file(str(deck))
        forces = sim.gather_atoms("f", 1, 3)
        # Zero velocities and LJ units give W = V P.
        virial = [
            sim.get_thermo(p) * sim.get_thermo("vol")
            for p in ("pxx", "pyy", "pzz", "pxy", "pxz", "pyz")
        ]
        print(
            json.dumps(
                {name: [sim.get_thermo("pe"), *forces, *virial]}, allow_nan=False
            )
        )
