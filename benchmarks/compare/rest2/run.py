"""Time a REST2 sweep of four solvated, coarse-grained villin replicas.

Use OpenMM's test.pdb for the C-alpha chain. Each solvent particle is one
bead. As in the reference deck only direct bonds exclude pair interactions.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import openmm

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from regressions.path.rest2.replay import DATA, frame, model
from tools.openmm_oracle.rest2 import context, measure


def sweep(engine):
    threads = int(os.environ["OMP_NUM_THREADS"])
    pdb = Path(openmm.__file__).parent / "app/data/test.pdb"
    chain = np.array(
        [
            line[30:54].split()
            for line in pdb.read_text().splitlines()
            if line.startswith("ATOM") and line[12:16].strip() == "CA"
        ],
        dtype=float,
    )
    side = 23
    length = side * DATA["length"]
    chain += length / 2 - chain.mean(axis=0)
    rng = np.random.default_rng(43)
    grid = np.indices((side,) * 3).reshape(3, -1).T
    water = (grid + 0.5) * DATA["length"] + rng.uniform(-0.2, 0.2, grid.shape)
    for site in chain:
        water = water[np.linalg.norm(water - site, axis=1) > DATA["sigma"]]
    xyz = np.vstack((chain, water))
    n = len(xyz)
    mask = (np.arange(n) < len(chain)).astype(float)
    bonds = np.arange(len(chain) - 1)[:, None] + [0, 1]
    d = dict(
        DATA, box=length, tags=np.arange(1, n + 1), charges=np.resize([0.12, -0.12], n)
    )
    temperatures = [300, 360, 432, 518.4]
    weights = [d["temperature"] / t for t in temperatures]
    kt = d["temperature"] * 1.380649e-23 / 1.602176634e-19
    positions = [xyz + rng.uniform(-0.04, 0.04, xyz.shape) for _ in weights]
    if engine == "cpu":
        h = model(d)
        replicas = [frame(d, x, mask, bonds) for x in positions]
    else:
        ctx = context(d, mask, bonds, "CPU", threads)
        positions = [x / 10 for x in positions]
    while True:
        energies = []
        start = perf_counter()
        for i, j in ((0, 1), (2, 3), (1, 2)):
            li, lj = weights[i], weights[j]
            if engine == "cpu":
                r = h.attempt(replicas[i], replicas[j], li, lj, 0.0)
                assert r.accepted
                energies.append([r.ui_x, r.uj_y, r.ui_y, r.uj_x])
            else:
                ctx.setPositions(positions[i])
                ii, ji = (measure(ctx, l)[0] for l in (li, lj))
                ctx.setPositions(positions[j])
                ij, jj = (measure(ctx, l)[0] for l in (li, lj))
                energies.append([ii, jj, ij, ji])
                delta = (ij + ji - ii - jj) / kt
                if 0.0 < math.exp(min(0.0, -delta)):
                    positions[i], positions[j] = positions[j], positions[i]
                else:
                    raise ValueError("Expected acceptance at draw zero")
        yield {
            "t_s": perf_counter() - start,
            "engine": engine,
            "atoms": 4 * n,
            "temperatures": temperatures,
            "threads": threads,
            "energies": energies,
            "openmm": openmm.version.full_version,
            "load": os.getloadavg(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("cpu", "openmm"), required=True)
    run = sweep(parser.parse_args().engine)
    next(run)
    for _ in range(5):
        print(json.dumps(next(run)), flush=True)
