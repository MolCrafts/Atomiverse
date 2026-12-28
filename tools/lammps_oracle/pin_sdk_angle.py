"""Print SDK angle run-zero records from single-rank LAMMPS."""

import json
from importlib.metadata import version
from pathlib import Path

from lammps import lammps
from pin_radial import observables

DECK = (Path(__file__).parent / "inputs/sdk-angle/in.angle").read_text()
XYZ = [(4, 4, 4), (5, 4.25, 4.5), (4.375, 5, 4.25)]


def pin(
    sim,
    name,
    label="lj9_6",
    *,
    xyz=XYZ,
    k=2.3,
    scales=(1,),
    typed=False,
    reverse=False,
    weight=0,
    sigma=1,
):
    positions = list(xyz)
    if len(scales) == 2:
        positions.extend((x + 9, y, z) for x, y, z in xyz)
    types = ([int(reverse), 0, int(not reverse)] if typed else [0] * 3) * len(scales)
    rows = [[0, int(typed), label, 0.8, sigma]]
    if typed:
        rows.extend([[0, 0, "lj12_6", 0.2, 0.85], [1, 1, "lj12_4", 0.6, 1.2]])
    params = [[k + i, 105 + i * 5, s] for i, s in enumerate(scales)]
    triples = [[3 * i, 3 * i + 1, 3 * i + 2] for i in range(len(scales))]
    topology = []
    for t, (i, j, h) in enumerate(triples, 1):
        topology.extend(
            [
                f"create_bonds single/bond 1 {i + 1} {j + 1}",
                f"create_bonds single/bond 1 {j + 1} {h + 1}",
                f"create_bonds single/angle {t} {i + 1} {j + 1} {h + 1}",
            ]
        )
    sim.commands_string(
        DECK.format(
            nt=max(types) + 1,
            na=len(params),
            weight=weight,
            atoms="\n".join(
                f"create_atoms {t + 1} single {x} {y} {z}"
                for t, (x, y, z) in zip(types, positions, strict=True)
            ),
            angles="\n".join(
                f"angle_coeff {i} {a} {b} {s}" for i, (a, b, s) in enumerate(params, 1)
            ),
            pairs="\n".join(
                f"pair_coeff {i + 1} {j + 1} {l} {e} {r}" for i, j, l, e, r in rows
            ),
            topology="\n".join(topology),
        )
    )
    v = observables(sim)
    print(
        json.dumps(
            dict(
                id=name,
                version=sim.version(),
                package=version("lammps"),
                positions=positions,
                types=types,
                triples=triples,
                params=params,
                coeffs=rows,
                s13=weight,
                energy=v[0],
                angle=sim.get_thermo("eangle"),
                pair=sim.get_thermo("evdwl"),
                forces=v[1:-6],
                virial=v[-6:],
            ),
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if (
            sim.version() != 20250722
            or sim.extract_setting("world_size") != 1
            or not sim.has_style("angle", "sdk")
            or not sim.has_style("pair", "lj/spica")
        ):
            raise RuntimeError("Require single-rank LAMMPS 20250722 with CG-SPICA")
        pin(sim, "combined")
        pin(sim, "bend", scales=(0,))
        for power in ("lj9_6", "lj12_4", "lj12_5", "lj12_6"):
            pin(sim, power, power, k=0)
        pin(sim, "ordinary", weight=1)
        pin(sim, "fraction", scales=(0.25,))
        pin(sim, "mixed", typed=True, scales=(0, 0.25))
        pin(sim, "reverse", typed=True, reverse=True)
        pin(sim, "disabled", typed=True, scales=(0, 0))
        pin(sim, "boundary", xyz=[(19.5, 4, 4), (0.5, 4.25, 4.5), (19.875, 5, 4.25)])
        pin(sim, "linear", xyz=[(4, 4, 4), (5, 4, 4), (6, 4.0005, 4)])
        for name, x in [("below", 4.99), ("minimum", 5), ("above", 5.01)]:
            pin(
                sim,
                name,
                "lj12_6",
                xyz=[(4, 4, 4), (5, 5, 4), (x, 4, 4)],
                k=0,
                sigma=2 ** (-1 / 6),
            )
