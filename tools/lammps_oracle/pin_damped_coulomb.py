"""Read native coul/dsf and coul/wolf totals from single-rank LAMMPS."""

import json
from pathlib import Path

from lammps import lammps
from pin_coulomb_special import CASES, CHARGES, replay, totals
from pin_screened_walk import gather

SITES = (Path(__file__).parent / "inputs/damped_coulomb/in.sites").read_text()


def cases(sim, interaction):
    for name, weights in CASES.items():
        if name in ("inside", "boundary", "outside"):
            continue  # Use isolated dimers to resolve the pair at the cutoff.
        charges = CHARGES[:-2] + (0, 0) if name == "edited" else CHARGES
        yield (
            name,
            replay(sim, charges, weights, interaction, 2 if name == "custom" else 1),
        )
    sim.commands_string(SITES.format(partner="", interaction=interaction))
    yield "isolated", gather(sim)
    for name, xyz in {
        "interior": "3.25 4.5 4.75",
        "inside": "8.984375 4 4",
        "boundary": "9 4 4",
        "outside": "9.015625 4 4",
    }.items():
        partner = f"create_atoms 2 single {xyz}\nset type 2 charge -0.5"
        for prefix in ("", "bonded-"):
            if prefix:
                partner += "\ncreate_bonds single/bond 1 1 2"
            sim.commands_string(SITES.format(partner=partner, interaction=interaction))
            yield prefix + name, gather(sim)


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        if sim.version() != 20250722 or sim.extract_setting("world_size") != 1:
            raise RuntimeError("Expected LAMMPS 20250722 running on one rank")
        for style in ("dsf", "wolf"):
            for alpha in (0.32, 0):
                interaction = f"pair_style coul/{style} {alpha} 7\npair_coeff * *"
                for case, raw in cases(sim, interaction):
                    row = {
                        "version": sim.version(),
                        "style": style,
                        "alpha": alpha,
                        "case": case,
                        "values": totals(raw),
                        "native": raw,
                    }
                    print(json.dumps(row, allow_nan=False))
