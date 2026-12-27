"""Print single-rank harmonic angle decks and run-zero observables in tag order."""

import json

from lammps import lammps
from pin_charmm_public_proof import bonded
from pin_evaluate_mirrors import BONDED, CHAIN
from pin_radial import observables


def pins(sim):
    if (
        sim.version() != 20250722
        or sim.extract_setting("world_size") != 1
        or not sim.has_style("angle", "harmonic")
    ):
        raise RuntimeError(
            "Require one rank of LAMMPS 20250722 with angle_style harmonic"
        )
    for name, xyz in (
        ("acute", [(5, 4.5, 4.25), (4, 4, 4), (4.25, 5, 3.5)]),
        ("obtuse", [(3, 4.5, 4.25), (4, 4, 4), (5.25, 4.75, 3.5)]),
        ("periodic", [(39.5, 1, 4.25), (0.25, 0.5, 4), (1, 39.5, 3.5)]),
        ("linear-limit", [(3, 4, 4), (4, 4, 4), (5, 4.0005, 4)]),
    ):
        row = bonded(sim, f"harmonic-{name}", "angle", xyz, [2.3, 112])
        row.update(angles=[[1, 2, 3]], angle_types=[1], params=[row["params"]])
        yield row

    for name, types in (("chain", [1, 2]), ("wrapped", [1, 2]), ("sparse", [2, 5])):
        deck = CHAIN
        interaction = BONDED["angle"]
        if name == "wrapped":
            interaction += "\ndisplace_atoms all move 7.5 6.75 6 units box"
        if name == "sparse":
            deck = deck.replace("angle/types 2", "angle/types 5")
            interaction = """angle_style harmonic
angle_coeff * 3 90
angle_coeff 2 2.3 112
angle_coeff 5 1.2 98
create_bonds single/angle 2 1 2 3
create_bonds single/angle 5 2 3 4"""
        sim.commands_string(deck.format(interaction=interaction))
        values = observables(sim)
        xyz = list(sim.gather_atoms("x", 1, 3))
        yield dict(
            id=f"harmonic-{name}",
            version=sim.version(),
            units="lj",
            side=12,
            tags=list(sim.gather_atoms("id", 0, 1)),
            positions=[xyz[i : i + 3] for i in range(0, 12, 3)],
            angles=[[1, 2, 3], [2, 3, 4]],
            angle_types=types,
            params=[[2.3, 112], [1.2, 98]],
            energy=values[0],
            forces=[values[i : i + 3] for i in range(1, 13, 3)],
            virial=values[13:],
        )


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as simulation:
        for record in pins(simulation):
            print(json.dumps(record, allow_nan=False))
