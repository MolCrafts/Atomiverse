"""Pin total Coulomb energies, forces and virials for bonded charge pairs."""

import json
from pathlib import Path

from lammps import lammps
from pin_screened_walk import gather

DECK = (Path(__file__).parent / "inputs/coulomb_special/in.special").read_text()
CHARGES = (0.75, -0.5, 0.5, -0.75, 0.625, -0.625, 0.25, -0.25)
ORDINARY = "1 1 1"
MIXED = "0.25 0.5 0.75"
CASES = {
    "ordinary": ORDINARY,
    "s12": "0 1 1",
    "s13": "1 0 1",
    "s14": "1 1 0",
    "mixed": MIXED,
    "zero": "0 0 0",
    "edited": MIXED,
    "custom": MIXED,
    "inside": MIXED,
    "boundary": MIXED,
    "outside": MIXED,
}
EWALD = """
pair_modify table 0
kspace_style ewald 1e-6
kspace_modify gewald 0.32 kmax/ewald 8 8 8
"""


def replay(sim, charges, weights, interaction, dielectric=1, x7=None):
    sim.commands_string(
        DECK.format(
            charges="\n".join(
                f"set type {i} charge {q}" for i, q in enumerate(charges, 1)
            ),
            x7=6 if x7 is None else x7,
            extra_bonds="" if x7 is None else (
                "create_bonds single/bond 1 1 4\ncreate_bonds single/bond 1 1 7"
            ),
            weights=weights,
            dielectric=dielectric,
            interaction=interaction,
        )
    )
    return gather(sim)


def totals(raw):
    return [raw["energy"][-1], *raw["force"], *raw["virial"]]


def pins(sim):
    for case, weights in CASES.items():
        x7 = {"inside": 5.999, "boundary": 6, "outside": 6.001}.get(case)
        charges = CHARGES[:-2] + (0, 0) if case == "edited" else CHARGES
        dielectric = 2 if case == "custom" else 1
        cut = replay(
            sim, charges, weights, "pair_style coul/cut 7\npair_coeff * *", dielectric, x7
        )
        yield {"style": "cut", "case": case, "values": totals(cut), "native": cut}
        if case == "custom":
            continue

        native = "pair_style coul/long 7\npair_coeff * *" + EWALD
        ordinary = replay(sim, charges, ORDINARY, native, x7=x7)
        weighted = replay(sim, charges, weights, native, x7=x7)
        # No pair is closer than 0.5. Only Lepton contributes real space.
        overlay = [
            "pair_style hybrid/overlay coul/long 0.5 lepton 7",
            "pair_coeff * * coul/long",
        ]
        for i, qi in enumerate(charges, 1):
            for j, qj in enumerate(charges[i - 1 :], i):
                overlay.append(
                    f'pair_coeff {i} {j} lepton "({qi})*({qj})*erfc(0.32*r)/r"'
                )
        exact = replay(sim, charges, ORDINARY, "\n".join(overlay) + EWALD, x7=x7)
        values = [
            e + (w - o)
            for e, w, o in zip(
                totals(exact), totals(weighted), totals(ordinary), strict=True
            )
        ]
        yield {
            "style": "long",
            "case": case,
            "values": values,
            "overlay": exact,
            "weighted": weighted,
            "ordinary": ordinary,
        }

    # Move the wrapped chain into a single image before copying its bonds.
    replicated = """
displace_atoms all move 1.5 0 0 units box
set atom * image 0 0 0
replicate 2 2 2
pair_style coul/cut 7
pair_coeff * *
"""
    mixed = replay(sim, CHARGES, MIXED, replicated)
    ordinary = replay(sim, CHARGES, ORDINARY, replicated)
    yield {
        "style": "cut",
        "case": "composed",
        "values": [m + o for m, o in zip(totals(mixed), totals(ordinary), strict=True)],
        "mixed": mixed,
        "ordinary": ordinary,
    }


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Expected LAMMPS 20250722 running on one rank")
        for row in pins(sim):
            print(json.dumps(row, allow_nan=False))
