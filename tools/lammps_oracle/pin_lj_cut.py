"""Print shifted and unshifted lj/cut records in atom ID order."""

import json
from pathlib import Path

from lammps import lammps
from pin_radial import run

BOX = (Path(__file__).parent / "inputs/lj_cut/in.typed").read_text()
TYPED = BOX.format(side=12, interaction="{interaction}")
DIAGONALS = "pair_coeff 1 1 1 1 2\npair_coeff 2 2 0.25 1.25 3"
CHAIN = """create_atoms 1 single 4 4 4
create_atoms 2 single 5 4.25 4.125
create_atoms 1 single 5.75 5 4.25
create_atoms 2 single {last}
create_atoms 1 single 4.25 4.5 5.25
bond_style zero
bond_coeff 1
special_bonds lj {weights}
create_bonds single/bond 1 1 2
create_bonds single/bond 1 2 3
create_bonds single/bond 1 3 4
"""


def pins(sim, shift):
    style = (
        f"pair_style lj/cut 2.25\npair_modify mix arithmetic shift {shift} tail no\n"
    )
    for name, i, j, cutoff in (
        ("scalar", 1, 1, 2.25),
        ("diag1", 1, 1, 2),
        ("diag2", 2, 2, 3),
        ("mixed", 1, 2, 2.5),
        ("override", 2, 1, 2.75),
    ):
        interaction = style + DIAGONALS
        if name == "override":
            interaction += "\npair_coeff 1 2 0.75 1.0625 2.75"
        if shift == "no" and name in ("scalar", "mixed"):
            atoms = f"create_atoms {i} single 4 4 4\ncreate_atoms {j} single 5 4.5 4.25\n"
            coeff = "pair_coeff * * 1 1" if name == "scalar" else DIAGONALS
            for side in (12, 16):
                deck = BOX.format(side=side, interaction="{interaction}")
                for point, tail in (("bare", "no"), ("tail", "yes")):
                    commands = atoms + style + coeff + f"\npair_modify tail {tail}"
                    yield f"{name}/{point}{side}/no", run(sim, commands, deck=deck)
        for point, end in (
            ("oblique", "5 4.5 4.25"),
            ("inside", f"{4 + cutoff - 1 / 64} 4 4"),
            ("cut", f"{4 + cutoff} 4 4"),
            ("outside", f"{4 + cutoff + 1 / 64} 4 4"),
        ):
            if name == "scalar":
                values = run(sim, style + "pair_coeff * * 1 1", end)
            else:
                atoms = (
                    f"create_atoms {i} single 4 4 4\ncreate_atoms {j} single {end}\n"
                )
                values = run(sim, atoms + interaction, deck=TYPED)
            yield f"{name}/{point}/{shift}", values

    for name, coeff in (("scalar", "pair_coeff * * 1 1"), ("typed", DIAGONALS)):
        for point, last, weights in (
            ("half", "5 5.75 4.5", "0.5 1 1"),
            ("chain", "5 5.75 4.5", "0 0.5 1"),
            ("scaled", "5 5.75 4.5", "1 0 0.25"),
            ("far", "6.75 5.25 4.5", "1 0 0.25"),
        ):
            atoms = CHAIN.format(last=last, weights=weights)
            yield f"{name}/{point}/{shift}", run(sim, atoms + style + coeff, deck=TYPED)


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722:
            raise RuntimeError(f"Expected LAMMPS 20250722, got {sim.version()}")
        for shift in ("yes", "no"):
            for key, values in pins(sim, shift):
                print(
                    json.dumps(
                        {"version": sim.version(), "case": key, "values": values},
                        allow_nan=False,
                    )
                )
