"""Extract ID-ordered Verlet records from single-rank LAMMPS."""

import argparse
import json
from pathlib import Path

import numpy as np
from lammps import lammps

INPUTS = Path(__file__).parent / "inputs" / "langevin"


def extract(sim, samples):
    version = sim.version()
    if version != 20250722:
        raise ValueError(version)
    deck = (INPUTS / "in.drag").read_text()
    for drag in (False, True):
        fix = "fix drag all langevin 0 0 1 1327" if drag else ""
        for step in (0, 1, 3, 7, 12):
            sim.commands_string(deck.format(step=step, drag=fix))
            print(
                json.dumps(
                    dict(
                        version=version,
                        drag=drag,
                        step=int(sim.get_thermo("step")),
                        energy=sim.get_thermo("pe"),
                        kinetic=sim.get_thermo("ke"),
                        **{
                            k: sim.extract_global(k)
                            for k in ("boltz", "ftm2v", "mvv2e", "dt")
                        },
                        **{k: list(sim.gather_atoms(k, 1, 3)) for k in "xvf"},
                    ),
                    allow_nan=False,
                )
            )
    deck = (INPUTS / "in.noise").read_text()
    seeds = range(12345, 12353)
    steps = (0, 1, 2, 12)
    raw = np.empty((len(seeds), len(steps), 2, 4096, 3))
    for i, seed in enumerate(seeds):
        for j, step in enumerate(steps):
            sim.commands_string(deck.format(seed=seed, step=step))
            if sim.get_thermo("step") != step:
                raise ValueError((seed, step))
            for k, key in enumerate("fv"):
                raw[i, j, k] = np.ctypeslib.as_array(
                    sim.gather_atoms(key, 1, 3)
                ).reshape(-1, 3)
    np.savez(samples, version=version, seeds=seeds, steps=steps, raw=raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as sim:
        extract(sim, parser.parse_args().samples)
