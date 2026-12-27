"""Pin LAMMPS lj/expand on the radial dimer deck."""

import json

from lammps import lammps
from pin_radial import run


def cases(delta):
    yield 4, [4.75, 4.5, 4.25], 1, 1
    yield 11.75, [0.5, 4.5, 4.25], 1, 1
    for offset in (-1 / 1024, 0, 1 / 1024):
        yield 4, [6.5 + delta + offset, 4, 4], 1, 1
    if delta:
        yield 4, [6.5 + delta / 2, 4, 4], 1, 1
    if delta > 0:
        yield 4, [4.125, 4, 4], 0.75, 0.1
        yield 4, [5.25, 4.5, 4.25], 1.75, 0.9


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722 and sim.has_style("pair", "lj/expand")
        for delta in (-0.25, 0, 0.25):
            for origin, end, eps, sigma in cases(delta):
                for shift in ("yes", "no"):
                    deck = (
                        f"pair_style lj/expand 2.5\npair_coeff * * {eps} {sigma} {delta}\n"
                        f"pair_modify shift {shift} tail no"
                    )
                    record = dict(
                        lammps=sim.version(),
                        origin=origin,
                        end=end,
                        params=[eps, sigma, delta, 2.5, shift == "yes"],
                        values=run(sim, deck, " ".join(map(str, end)), origin=origin),
                    )
                    print(json.dumps(record, allow_nan=False))
