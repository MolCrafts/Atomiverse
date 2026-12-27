"""Print single-rank LAMMPS SPICA lj9_6 decks and results as JSON lines."""

import json
from importlib.metadata import version
from pathlib import Path

from lammps import lammps
from pin_radial import DIMER, OBLIQUE, observables, run

INPUT = Path(__file__).parent / "inputs"
MIXED = (INPUT / "mie-cut/in.mixed").read_text()
CHAIN = (INPUT / "pair-table/in.chain").read_text()
TABLE = [[0, 0, 1, 1, 2], [1, 1, 0.8, 1.1], [0, 1, 1.2, 0.95, 2.5]]


def pin(
    sim,
    name,
    *,
    typed=False,
    reverse=False,
    shift=False,
    origin=4,
    end=OBLIQUE,
    extra=(),
    chain=0,
):
    rows = TABLE if typed else [[0, 0, 1, 1]]
    commands = ["pair_style lj/spica 3.0"]
    for i, j, *values in rows:
        commands.append(
            f"pair_coeff {i + 1} {j + 1} lj9_6 " + " ".join(map(str, values))
        )
    commands.append(f"pair_modify shift {'yes' if shift else 'no'} tail no")
    atoms = [
        [int(reverse), origin, 4, 4],
        [int(typed and not reverse), *map(float, end.split())],
        *extra,
    ]
    special = [1, 1, 1]
    if chain:
        special = [0, 0.25, 0.75]
        atoms[1:1] = [[0, 9, 4, 4], [1, 9, 9, 4]][: chain - 2]
        sim.commands_string(
            CHAIN.format(
                atoms="\n".join(
                    f"create_atoms {t + 1} single {x} {y} {z}" for t, x, y, z in atoms
                ),
                bonds="\n".join(
                    f"create_bonds single/bond 1 {i} {i + 1}" for i in range(1, chain)
                ),
                weights=" ".join(map(str, special)),
                interaction="\n".join(commands),
            )
        )
        values = observables(sim)
    else:
        deck = MIXED if typed else DIMER
        if reverse:
            deck = deck.replace("1 single {origin}", "2 single {origin}").replace(
                "2 single {end}", "1 single {end}"
            )
        create = [f"create_atoms {t + 1} single {x} {y} {z}" for t, x, y, z in extra]
        values = run(sim, "\n".join(create + commands), end, origin=origin, deck=deck)
    print(
        json.dumps(
            dict(
                case=name,
                version=sim.version(),
                package=version("lammps"),
                atoms=atoms,
                coeffs=rows if typed else rows[0][2:],
                cutoff=3,
                shift=shift,
                special=special,
                values=values,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722 and sim.extract_setting("world_size") == 1
        assert all(sim.has_style("pair", style) for style in ("lj/spica", "lj/sdk"))
        run(sim, "pair_style lj/spica 3.0\npair_coeff 1 1 lj9_6 1 1")
        pin(sim, "repulsive")
        pin(sim, "attractive", end="5.25 4.5 4.25")
        pin(sim, "minimum", end=f"{4 + 1.5 ** (1 / 3)} 4 4")
        pin(sim, "shift", shift=True)
        pin(sim, "image", origin=11.75, end="0.5 4.5 4.25")
        pin(sim, "cross", typed=True)
        pin(sim, "reversed", typed=True, reverse=True)
        for name, x in [("inside", 6.49999), ("cut", 6.5), ("outside", 6.50001)]:
            pin(sim, name, typed=True, end=f"{x} 4 4")
        pin(
            sim,
            "cluster",
            typed=True,
            shift=True,
            extra=[[0, 4, 5, 4.25], [1, 5, 5.5, 5]],
        )
        for count, name in enumerate(("excluded", "one-three", "one-four"), 2):
            pin(sim, name, typed=True, chain=count, shift=True)
