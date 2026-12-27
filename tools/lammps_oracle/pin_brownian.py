"""Print single-rank LAMMPS first and second raw displacement moments."""

import json
from pathlib import Path

from lammps import lammps

deck = (Path(__file__).parent / "inputs/brownian/in.brownian").read_text()
with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
    assert sim.version() == 20250722 and sim.has_style("fix", "brownian")
    for rng, steps in (("none", 1), ("none", 100), ("gaussian", 100)):
        for field, seed in (("0 0 0", 314159), ("0.5 -0.25 0.125", 8675309)):
            settings = dict(field=field, seed=seed, rng=rng, steps=steps)
            sim.commands_string(deck.format(**settings))
            assert sim.get_natoms() == 16384
            values = sim.extract_compute("moments", 0, 1)
            print(
                json.dumps(
                    dict(
                        version=sim.version(),
                        **settings,
                        mean=values[:3],
                        second=values[3:6],
                    )
                )
            )
