"""Pin metal-unit Fourier angles with single-rank LAMMPS 22 July 2025."""

import json

from lammps import lammps
from pin_charmm_public_proof import OBLIQUE, bonded, fields
from pin_evaluate_mirrors import ANGLES, CHAIN
from pin_radial import observables


def pins(sim):
    if (
        sim.version() != 20250722
        or sim.extract_setting("world_size") != 1
        or not sim.has_style("angle", "fourier")
    ):
        raise RuntimeError("Require single-rank LAMMPS 20250722 with angle fourier")
    both = [2.3, 0.4, -0.7, 1.2]
    acute = [*OBLIQUE[:2], (4.4, 5.1, 3.6)]
    for name, xyz, params in [
        ("acute", acute, both),
        ("obtuse", OBLIQUE[:3], both),
        ("constant", acute, [2, -1, 0, 0]),
        ("first", acute, [2, 0, -1, 0]),
        ("second", acute, [2, 0, 0, 1]),
        ("off", acute, [0, *both[1:]]),
        ("parallel", [(3, 4, 4), (5, 4, 4), (4, 4.00048828125, 4)], both),
        ("antiparallel", [(4, 4, 4), (5, 4, 4), (6, 4.00048828125, 4)], both),
        ("straight", [(4, 4, 4), (5, 4, 4), (6, 4, 4)], both),
        ("cross", [(39.5, 4, 4), (0.25, 4.5, 4.25), (1, 4.2, 5.4)], both),
    ]:
        yield dict(
            angles=[[0, 1, 2, 0]],
            **bonded(sim, f"fourier-{name}", "angle", xyz, params),
        )

    rows = [both, [-1.2, 0.8, 1.3, -0.4]]
    interaction = (
        "angle_style fourier\n"
        + "\n".join(f"angle_coeff {i} {fields(row)}" for i, row in enumerate(rows, 1))
        + ANGLES
    )
    sim.commands_string(
        CHAIN.replace("units lj", "units metal").format(interaction=interaction)
    )
    values = observables(sim)
    xyz = list(sim.gather_atoms("x", 1, 3))
    yield dict(
        id="fourier-chain",
        version=sim.version(),
        units="metal",
        side=12,
        tags=[1, 2, 3, 4],
        types=[1] * 4,
        params=rows,
        angles=[[0, 1, 2, 0], [1, 2, 3, 1]],
        positions=[xyz[i : i + 3] for i in range(0, 12, 3)],
        energy=values[0],
        forces=[values[i : i + 3] for i in range(1, 13, 3)],
        virial=values[-6:],
    )


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        for case in pins(sim):
            print(json.dumps(case, allow_nan=False))
