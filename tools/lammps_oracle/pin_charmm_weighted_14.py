"""Print weighted CHARMM torsion records from single-rank LAMMPS."""

import argparse
import json
from pathlib import Path

from lammps import lammps
from pin_screened_walk import gather

DECK = Path(__file__).parent / "inputs/charmm_weighted_14/in.charmm"
CROSS = "pair_coeff 1 2 0.3 1.05 0.6 2"
ZERO = "1.5 3 37 0", "1 2 3 4"
FULL = "1.5 3 37 1", "1 2 3 4"
HALF = "0 2 0 0.5", "2 3 4 5"
CASES = (
    ("zero", CROSS, [ZERO]),
    ("unit", CROSS, [FULL]),
    ("mixed", "", [FULL]),
    ("inherited", "pair_coeff 1 2 0.3 1.05", [FULL]),
    ("endpoint_only", CROSS, [HALF]),
    ("split", CROSS, [("1.5 3 37 0.25", "1 2 3 4"), ("0 1 0 0.75", "4 5 6 1")]),
    ("repeated", CROSS, [FULL, ("0.25 2 120 0", "4 3 2 1")]),
    ("shared", CROSS, [FULL, HALF, ("0 1 0 0.25", "1 2 3 9")]),
    ("duplicate", CROSS, [FULL, ("0 1 0 1", "4 3 2 1")]),
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("lj", "coul"))
    parser.add_argument(
        "--isolated", action="store_true", help="Separate the ordinary dimer"
    )
    args = parser.parse_args()
    only = args.only
    template = DECK.read_text()
    if args.isolated:
        template = template.replace("11.25 10.5 10.25", "15 10.5 10.25")
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        version = sim.version()
        if version != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {version}")
        for case, cross, terms in CASES:
            records = "\n".join(
                f"dihedral_coeff {i} {coeff}\ncreate_bonds single/dihedral {i} {order}"
                for i, (coeff, order) in enumerate(terms, 1)
            )
            deck = template.format(types=len(terms), cross=cross, records=records)
            if only == "lj":
                deck = deck.replace("run 0", "set atom * charge 0\nrun 0")
            elif only == "coul":
                lines = deck.splitlines()
                for index, line in enumerate(lines):
                    if line.startswith("pair_coeff "):
                        fields = line.split()
                        fields[3] = "0"
                        if len(fields) == 7:
                            fields[5] = "0"
                        lines[index] = " ".join(fields)
                deck = "\n".join(lines)
            sim.commands_string(deck)
            row = {"case": case, "version": version, "edihed": sim.get_thermo("edihed")}
            if only:
                row["case"] += "_" + only
            print(json.dumps({**row, **gather(sim)}, allow_nan=False))
