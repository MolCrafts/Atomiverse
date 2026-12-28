"""Alternate full four-energy attempts against a persistent OpenMM CPU Context."""

import argparse
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import openmm
from replay import DATA, frame, model

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.openmm_oracle.rest2 import context, measure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    threads = int(os.environ["OMP_NUM_THREADS"])
    side = 36
    n = side**3
    grid = np.indices((side,) * 3).reshape(3, -1).T
    rng = np.random.default_rng(43)
    x = (grid + 0.5) * 3.3 + rng.uniform(-0.2, 0.2, (n, 3))
    y = x + rng.uniform(-0.04, 0.04, x.shape)
    mask = (grid[:, 0] % 4 == 0).astype(float)
    bonds = np.arange(0, n, 8)[:, None] + [0, 1]
    d = dict(
        DATA,
        box=side * 3.3,
        tags=np.arange(1, n + 1),
        charges=np.tile([0.12, -0.12], n // 2),
    )
    a, b = [frame(d, v, mask, bonds) for v in (x, y)]
    h = model(d)
    ctx = context(d, mask, bonds, "CPU", threads)
    positions = [x / 10, y / 10]

    def oracle():
        states = []
        for xyz in positions:
            ctx.setPositions(xyz)
            states.extend(measure(ctx, l) for l in d["lambdas"])
        energies = [states[k][0] for k in (0, 3, 2, 1)]
        delta = (sum(energies[2:]) - sum(energies[:2])) / (
            d["temperature"] * 1.380649e-23 / 1.602176634e-19
        )
        if 0.0 < math.exp(min(0.0, -delta)):
            positions.reverse()
        return energies

    def cpu():
        r = h.attempt(a, b, 1.0, 0.25, 0.0)
        assert r.accepted
        return [r.ui_x, r.uj_y, r.ui_y, r.uj_x]

    print(openmm.version.full_version, n, threads, d["cutoff"], os.getloadavg())
    for _ in range(args.runs):
        for fn in (oracle, cpu):
            t = perf_counter()
            values = fn()
            print(
                openmm.version.full_version,
                fn.__name__,
                perf_counter() - t,
                values,
                flush=True,
            )
    print(os.getloadavg())


if __name__ == "__main__":
    main()
