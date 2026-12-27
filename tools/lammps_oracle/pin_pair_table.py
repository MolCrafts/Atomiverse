"""Emit single-rank LAMMPS table linear pins in LJ units."""

import json
from pathlib import Path

from lammps import lammps
from pin_radial import observables, run

folder = Path(__file__).parent / "inputs/pair-table"
path = folder / "tables"
sections = {}
for block in path.read_text().strip().split("\n\n")[1:]:
    if "\nN " in block:
        key, header = block.splitlines()
        continue
    rows = [list(map(float, line.split()[1:])) for line in block.splitlines()]
    sections[key] = [
        *zip(*rows, strict=True),
        3,
        [-2, 0.5] if "FPRIME" in header else None,
        "RSQ" in header,
    ]

with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
    assert sim.version() == 20250722 and sim.has_style("pair", "table")
    assert sim.extract_setting("world_size") == 1
    for name, section, length, cut, origin, end in [
        ("off-knot", "SQUARE", 5, 3, 4, [5.25, 4.5, 4.25]),
        ("inner", "SQUARE", 5, 3, 4, [5, 4, 4]),
        ("knot", "SQUARE", 5, 3, 4, [5, 5, 5]),
        ("cut", "SQUARE", 5, 3, 4, [7, 4, 4]),
        ("outside", "SQUARE", 5, 3, 4, [7.125, 4, 4]),
        ("periodic", "RADIUS", 9, 3, 0.5, [11, 4.25, 4.5]),
        ("short", "IRREGULAR", 8, 2.6, 4, [6.5, 4.25, 4.375]),
        ("resample", "SQUARE", 7, 2.75, 4, [5.5, 4.5, 4.5]),
    ]:
        values = run(
            sim,
            f'pair_style table linear {length}\npair_coeff 1 1 "{path}" {section} {cut}',
            end=" ".join(map(str, end)),
            origin=origin,
        )
        params = sections[section].copy()
        params[3] = cut
        print(
            json.dumps(
                dict(
                    case=name,
                    version=sim.version(),
                    atoms=[[0, origin, 4, 4], [0, *end]],
                    length=length,
                    params=params,
                    values=values,
                ),
                allow_nan=False,
            )
        )
    for name, weights in [
        ("excluded", [0, 0, 0]),
        ("chain", [0, 0.25, 0.75]),
        ("fractional", [0.5, 0.25, 1]),
    ]:
        atoms = [
            [1, 4, 4, 4],
            [0, 5, 4.25, 4.125],
            [1, 5.75, 5, 4.25],
            [0, 6.5, 5.25, 5],
        ]
        keys = [(0, 0, "RADIUS"), (1, 0, "IRREGULAR"), (1, 1, "SQUARE")]
        deck = (
            (folder / "in.chain")
            .read_text()
            .format(
                atoms="\n".join(
                    f"create_atoms {t + 1} single {x} {y} {z}" for t, x, y, z in atoms
                ),
                weights=" ".join(map(str, weights)),
                bonds="\n".join(
                    f"create_bonds single/bond 1 {i} {i + 1}" for i in range(1, 4)
                ),
                interaction="pair_style table linear 5\n"
                + "\n".join(
                    f'pair_coeff {j + 1} {i + 1} "{path}" {key}' for i, j, key in keys
                ),
            )
        )
        sim.commands_string(deck)
        print(
            json.dumps(
                dict(
                    case=name,
                    version=sim.version(),
                    atoms=atoms,
                    length=5,
                    params=[[i, j, sections[key]] for i, j, key in keys],
                    special=weights,
                    values=observables(sim),
                ),
                allow_nan=False,
            )
        )
