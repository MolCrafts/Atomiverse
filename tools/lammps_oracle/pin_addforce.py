"""Print single-rank metal-unit fix addforce references, sorted by atom ID."""

import json
from pathlib import Path

from lammps import lammps

DECK = (Path(__file__).parent / "inputs/addforce/in.addforce").read_text()
PAIRS = {
    "zero": "pair_style zero 3\npair_coeff * *",
    "lj": "pair_style lj/cut 3\npair_coeff * * 0.2 1\npair_modify shift yes",
}


def pins(sim):
    for pair, interaction in PAIRS.items():
        for case, selected, force in (
            ("control", 1, "0 0 0"),
            ("empty", 3, "0.5 -0.25 0.125"),
            ("pull", 1, "0.5 -0.25 0.125"),
        ):
            sim.commands_string(
                DECK.format(interaction=interaction, selected=selected, force=force)
            )
            for step in range(3 if pair == "zero" else 1):
                if step:
                    sim.command("run 1 pre no post no")
                pressure = sim.extract_compute("pv", 0, 1)
                scale = sim.get_thermo("vol") / sim.extract_global("nktv2p")
                yield {
                    "version": sim.version(),
                    "case": f"{pair}/{case}/{step}",
                    "pull": sim.extract_fix("pull", 0, 0),
                    "pe": sim.get_thermo("pe"),
                    "force": list(sim.gather_atoms("f", 1, 3)),
                    "image": list(sim.gather_atoms("image", 0, 3)),
                    "virial": [pressure[i] * scale for i in range(6)],
                }


if __name__ == "__main__":
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        assert sim.version() == 20250722
        for record in pins(sim):
            print(json.dumps(record, allow_nan=False))
