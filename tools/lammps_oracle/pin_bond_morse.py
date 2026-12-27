"""Emit single-rank, metal-unit LAMMPS Morse bond pins."""

import json
from pathlib import Path

from lammps import lammps
from pin_charmm_public_proof import fields

DECK = (Path(__file__).parent / "inputs/bond_morse/in.single").read_text()
START = (4, 4, 4)
CASES = {
    "compressed": [START, (4.75, 4.5, 4.25)],
    "stretched": [START, (5.5, 3.5, 4.75)],
    "equilibrium": [START, (5.25, 4, 4)],
    "periodic": [(0.25, 4, 4), (19.5, 4.5, 3.75)],
    "mixed": [START, (4.75, 4.5, 4.25), (6, 4, 5), (7, 5, 4.75)],
    "overlap": [START, START],
    "batch": [
        START, START, (5, 4, 4), (6.25, 4, 4), (7, 5, 4.75),
        (8.5, 4.75, 5), (9, 5, 4), (10, 4, 4.5), (11, 4.25, 4), (12, 5, 4),
    ],
}


def pins(sim):
    if sim.version() != 20250722 or not sim.has_style("bond", "morse"):
        raise RuntimeError("Requires LAMMPS 20250722 with bond_style morse")
    for name, xyz in CASES.items():
        params = [(2.5, 1.75, 1.25)]
        if name in ("mixed", "batch"):
            params.append((3, 0.8, 1.0))
        bonds = [(1 + i % len(params), i + 1, i + 2) for i in range(len(xyz) - 1)]
        commands = [f"bond_coeff {i} {fields(p)}" for i, p in enumerate(params, 1)]
        commands.extend(f"create_bonds single/bond {fields(b)}" for b in bonds)
        sim.commands_string(
            DECK.format(
                side=20,
                ntypes=1,
                nbonds=len(params),
                atoms="\n".join(f"create_atoms 1 single {fields(p)}" for p in xyz),
                interaction="\n".join(commands),
            )
        )
        forces = list(sim.gather_atoms("f", 1, 3))
        pressure = sim.extract_compute("pv", 0, 1)
        scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
        yield {
            "id": name,
            "version": sim.version(),
            "units": "metal",
            "side": 20,
            "tags": list(sim.gather_atoms("id", 0, 1)),
            "positions": xyz,
            "bonds": bonds,
            "params": params,
            "ebond": sim.get_thermo("ebond"),
            "energy": sim.get_thermo("pe"),
            "forces": [forces[i : i + 3] for i in range(0, len(forces), 3)],
            "virial": [pressure[i] * scale for i in range(6)],
        }


if __name__ == "__main__":
    with lammps(cmdargs=["-screen", "none", "-log", "none"]) as sim:
        for case in pins(sim):
            print(json.dumps(case, allow_nan=False))
