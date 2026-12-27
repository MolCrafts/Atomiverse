"""Print total PE, ID-ordered forces and extensive virials for Evaluate."""

import json
from pathlib import Path

from lammps import lammps
from pin_radial import observables, run
from pin_screened_walk import replay

CHAIN = (Path(__file__).parent / "inputs/evaluate_mirrors/in.chain").read_text()
ANGLES = """
create_bonds single/angle 1 1 2 3
create_bonds single/angle 2 2 3 4
"""
BONDED = {
    "bond": """bond_style harmonic
bond_coeff 1 3.2 1.1
bond_coeff 2 2.1 1.3
create_bonds single/bond 1 1 2
create_bonds single/bond 2 2 3
create_bonds single/bond 1 3 4""",
    "angle": "angle_style harmonic\nangle_coeff 1 2.3 112\nangle_coeff 2 1.2 98"
    + ANGLES,
    "cosine": "angle_style cosine\nangle_coeff 1 2.3\nangle_coeff 2 1.2" + ANGLES,
    "dihedral": """dihedral_style multi/harmonic
dihedral_coeff 1 0.5 -1.3 0.8 0.4 -0.2
create_bonds single/dihedral 1 1 2 3 4""",
}
FIELD = """pair_style zero 3
pair_coeff * *
set atom 1 charge 0.75 image 1 -1 0
set atom 2 charge -0.5 image 0 0 1
fix field all efield 0.1 -0.2 0.35
fix_modify field energy yes virial no"""
SPLIT = """set atom 1 charge 1
set atom 2 charge -1
pair_style lj/cut/coul/long 3
pair_coeff * * 0.1 1
pair_modify shift yes table 0
kspace_style {style} 1e-9
kspace_modify gewald 0.35 {settings}"""


def _version(sim):
    if sim.version() != 20250722:
        raise RuntimeError(f"Expected LAMMPS 20250722, got {sim.version()}")
    return sim.version()


def rb_pins(sim):
    yield "version", _version(sim)
    sim.file(str(Path(__file__).parent / "inputs/evaluate_mirrors/in.rb"))
    yield "interior", observables(sim)
    sim.commands_string("displace_atoms all move 7 0 0 units box\nrun 0 post no")
    yield "wrapped", observables(sim)


def pins(sim):
    yield "version", _version(sim)
    yield (
        "born",
        run(
            sim,
            "pair_style born 3\npair_coeff * * 10 0.3 0.5 0.2 0.1\npair_modify shift yes",
        ),
    )
    for name, interaction in BONDED.items():
        sim.commands_string(CHAIN.format(interaction=interaction))
        yield name, observables(sim)
    for units in ("lj", "metal"):
        yield f"field-{units}", run(sim, FIELD, units=units)
    for name, style, settings in (
        ("ewald8", "ewald", "kmax/ewald 8 8 8"),
        ("ewald12", "ewald", "kmax/ewald 12 12 12"),
        ("pppm", "pppm", "mesh 32 32 32 order 6 diff ik"),
    ):
        deck = SPLIT.format(style=style, settings=settings)
        yield name, run(sim, deck, end="8.25 7.125 6.375")


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        records = dict(pins(sim))
    for name, lj, coul in (
        ("ordinary", "1 1 1", "1 1 1"),
        ("scaled", "0.25 0.5 0.75", "0.875 0.625 0.375"),
    ):
        row = replay("lj/cut/coul/long", lj, coul)
        records[name] = [row["energy"][-1], *row["force"], *row["virial"]]
    print(json.dumps(records, indent=2, allow_nan=False))
