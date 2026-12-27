"""Pin metal-unit CHARMM angles with single-rank LAMMPS 22 July 2025."""

import json

from lammps import lammps
from pin_charmm_public_proof import OBLIQUE, bonded, fields
from pin_evaluate_mirrors import ANGLES, CHAIN
from pin_radial import observables


def pins(sim):
    if (
        sim.version() != 20250722
        or sim.extract_setting("world_size") != 1
        or not sim.has_style("angle", "charmm")
    ):
        raise RuntimeError("Require single-rank LAMMPS 20250722 with angle charmm")
    both = [2.3, 108, 0.7, 1.8]
    acute = [*OBLIQUE[:2], (4.4, 5.1, 3.6)]
    for name, xyz, params in [
        ("acute", acute, both),
        ("obtuse", OBLIQUE[:3], both),
        ("bend", acute, [2.3, 108, 0, 1.8]),
        ("ub", acute, [0, 108, 0.7, 1.8]),
        ("off", acute, [0, 108, 0, 1.8]),
        ("rest", [(4, 4, 4), (5, 5, 4.5), (6, 4, 4)], [0, 108, 0.7, 2]),
        ("floor", [(4, 4, 4), (5, 4, 4), (6, 4.0005, 4)], both),
        ("cross", [(39.5, 4, 4), (0.25, 4.5, 4.25), (1, 4.2, 5.4)], both),
    ]:
        yield bonded(sim, f"charmm-{name}", "angle", xyz, params)

    rows = [both, [1.2, 98, 0.4, 2.1]]
    interaction = (
        "angle_style charmm\n"
        + "\n".join(f"angle_coeff {i} {fields(row)}" for i, row in enumerate(rows, 1))
        + ANGLES
    )
    sim.commands_string(
        CHAIN.replace("units lj", "units metal").format(interaction=interaction)
    )
    values = observables(sim)
    xyz = list(sim.gather_atoms("x", 1, 3))
    yield dict(
        id="charmm-chain",
        version=sim.version(),
        units="metal",
        side=12,
        tags=[1, 2, 3, 4],
        types=[1] * 4,
        params=rows,
        positions=[xyz[i : i + 3] for i in range(0, 12, 3)],
        energy=values[0],
        forces=[values[i : i + 3] for i in range(1, 13, 3)],
        virial=values[-6:],
    )


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        for case in pins(sim):
            print(json.dumps(case, allow_nan=False))
