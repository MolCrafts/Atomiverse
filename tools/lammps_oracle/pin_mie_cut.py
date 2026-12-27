"""Print mie/cut input parameters and tag-ordered LAMMPS observables."""

import json
from pathlib import Path

from lammps import lammps
from pin_radial import DIMER, OBLIQUE, run

MIXED = (Path(__file__).parent / "inputs/mie-cut/in.mixed").read_text()
FRACTIONAL = [1.2, 0.93, 13.5, 5.25]
DIAGONALS = [[0, 0, *FRACTIONAL, 2.5], [1, 1, 0.7, 1.1, 10.2, 6.3, 3.0]]


def pin(
    sim, name, coeffs, *, shift=False, mix="geometric", origin=4, end=OBLIQUE, extra=()
):
    typed = isinstance(coeffs[0], list)
    atoms = [[0, origin, 4, 4], [int(typed), *map(float, end.split())], *extra]
    commands = [f"create_atoms {t + 1} single {x} {y} {z}" for t, x, y, z in extra]
    commands.append("pair_style mie/cut 3")
    for i, j, *values in coeffs if typed else [[0, 0, *coeffs]]:
        commands.append(f"pair_coeff {i + 1} {j + 1} " + " ".join(map(str, values)))
    commands.append(f"pair_modify mix {mix} shift {'yes' if shift else 'no'} tail no")
    values = run(
        sim, "\n".join(commands), end, origin=origin, deck=MIXED if typed else DIMER
    )
    print(
        json.dumps(
            dict(
                version=sim.version(),
                case=name,
                atoms=atoms,
                cutoff=3,
                coeffs=coeffs,
                shift=shift,
                mix=mix,
                values=values,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722 and sim.has_style("pair", "mie/cut")
        pin(sim, "lj", [1, 1, 12, 6])
        pin(sim, "fractional", FRACTIONAL)
        pin(sim, "shift", FRACTIONAL, shift=True)
        pin(sim, "image", FRACTIONAL, origin=11.75, end="0.5 4.5 4.25")
        pin(sim, "close", [1, 1, 6.01, 6], end="5.25 4.5 4.25")
        pin(sim, "near-minimum", FRACTIONAL, end="5.043 4 4")
        for label, x in [("inside", 6.875), ("cut", 7), ("outside", 7.125)]:
            pin(sim, label, FRACTIONAL, end=f"{x} 4 4")
        for rule in ("geometric", "arithmetic", "sixthpower"):
            pin(sim, rule, DIAGONALS, mix=rule, shift=True)
        cross = DIAGONALS + [[0, 1, 0.8, 1, 11, 4.5, 2]]
        pin(sim, "cross-cut", cross, end="6 4 4")
        pin(sim, "cluster", cross, extra=[[0, 4, 5, 4.25], [1, 5, 5.5, 5]])
