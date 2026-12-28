"""Pin LAMMPS periodic dihedral energies, torques projected to forces and virials."""

import json
from importlib.metadata import version
from pathlib import Path

from lammps import lammps
from pin_charmm_public_proof import OBLIQUE, fields, run

ROOT = Path(__file__).parent / "inputs" / "dihedral-table"
TABLE = ROOT / "torsions.table"
DECK = (ROOT / "in.single").read_text()
ONE = [(1, 1, 2, 3, 4)]


def pin(
    name,
    positions,
    sections=("RAD",),
    tuples=ONE,
    points=17,
    reject=False,
    style="linear",
):
    params = dict(sections=sections, tuples=tuples, points=points)
    if style != "linear":
        params["style"] = style
    commands = [
        "pair_style zero 8",
        "pair_coeff * *",
        f"dihedral_style table {style} {points}",
        *(f'dihedral_coeff {i} "{TABLE}" {s}' for i, s in enumerate(sections, 1)),
        *(f"create_bonds single/dihedral {fields(row)}" for row in tuples),
    ]
    with lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Requires single-rank LAMMPS 20250722")
        try:
            record = run(
                sim,
                "table-" + name,
                positions,
                params,
                "\n".join(commands),
                deck=DECK.replace("{nd}", str(len(sections))),
            )
        except Exception as error:
            if not reject or "dihedral" not in str(error).lower():
                raise
            record = dict(
                id=name,
                version=sim.version(),
                params=params,
                rejection=str(error).splitlines()[0],
            )
        else:
            if reject:
                raise AssertionError(f"LAMMPS accepted {name}")
            record["edihed"] = sim.get_thermo("edihed")
        print(
            json.dumps(dict(**record, package=version("lammps")), allow_nan=False),
            flush=True,
        )


if __name__ == "__main__":
    for section in ("RAD", "DEG", "PERTURB", "SHIFT", "NOFORCE"):
        pin(section, OBLIQUE, [section])
        pin("spline-" + section, OBLIQUE, [section], style="spline")
    pin("reverse", OBLIQUE, tuples=[(1, 4, 3, 2, 1)])
    pin("mirror", [(x, y, 10 - z) for x, y, z in OBLIQUE])
    pin("crossing", [((x - 5) % 40, y, z) for x, y, z in OBLIQUE])
    pin(
        "overlap",
        [*OBLIQUE, (6.8, 6.2, 4.5)],
        ["RAD", "NOFORCE"],
        [*ONE, (2, 2, 3, 4, 5)],
    )
    for x in (-1, 1):
        for z in (-0.125, 0, 0.125):
            pin(f"plane-{x}-{z}", [(4, 4, 4), (5, 4, 4), (5, 5, 4), (5 + x, 5, 4 + z)])
    pin("grid", OBLIQUE, points=2, reject=True)
    for section in ("ORDER", "TURN", "REPEAT", "BAD", "SHORT"):
        pin(section, OBLIQUE, [section], reject=True)
