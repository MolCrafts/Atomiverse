"""Print single-rank angle table pins from LAMMPS 22 July 2025 Update 4."""

import json
from pathlib import Path

from lammps import lammps
from pin_charmm_public_proof import OBLIQUE, RIGHT, SINGLE, run

TABLE = Path(__file__).parent / "inputs/angle-table/bend.table"


def pins(sim):
    if (
        sim.version() != 20250722
        or sim.extract_setting("world_size") != 1
        or not sim.has_style("angle", "table")
    ):
        raise RuntimeError("Require single-rank LAMMPS 20250722 with angle table")
    deck = SINGLE.replace("angle/types 1", "angle/types 2").replace(
        "NULL virial", "NULL angle"
    )
    for mode in ("linear", "spline"):
        for name, xyz in [
            ("knot", RIGHT[:3]),
            ("acute", [*OBLIQUE[:2], (4.4, 5.1, 3.6)]),
            ("mixed", OBLIQUE),
            ("cross", [(39.5, 4, 4), (0.25, 4.5, 4.25), (1, 4.2, 5.4)]),
            ("floor", [(4, 4, 4), (5, 4, 4), (6, 4.0005, 4)]),
            ("above", [(4, 4, 4), (5, 4, 4), (4, 4.002, 4)]),
        ]:
            interaction = f"""pair_style zero 8
pair_coeff * *
angle_style table {mode} 13
angle_coeff 1 "{TABLE}" BEND
angle_coeff 2 "{TABLE}" OTHER
create_bonds single/angle 1 1 2 3"""
            if name == "mixed":
                interaction += "\ncreate_bonds single/angle 2 2 3 4"
            yield run(
                sim, f"table-{mode}-{name}", xyz, [13, mode], interaction, deck=deck
            )


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        for case in pins(sim):
            print(json.dumps(case, allow_nan=False))
