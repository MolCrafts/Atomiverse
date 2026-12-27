"""Time complete paired windows at reduced density 0.8, with seeded jitter.

From the repository root use PYTHONPATH=. and run this file with cpu openmm
or cuda cpu. Set OMP_NUM_THREADS and OPENMM_CPU_THREADS to the same count.
"""

import argparse
import json
import os
from time import perf_counter

import molpy
import numpy as np
from atomiverse import NeighborList, SoftCorePerturbation
from atomiverse.potentials.pair import CoulSoft, LJSoft


def compare(backends, charged, lattice):
    n = 16 if lattice == "fcc" else 36
    sigma, cutoff = 3.0, 8.0
    sites_per_cell = 1
    sites = np.indices((n, n, n)).reshape(3, -1).T
    if lattice == "fcc":
        basis = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
        sites = (sites[:, None, :] + basis).reshape(-1, 3)
        sites_per_cell = len(basis)
    spacing = sites_per_cell ** (1 / 3) * sigma / 0.8 ** (1 / 3)
    box = n * spacing
    positions = (
        sites + np.random.default_rng(42).uniform(0.4, 0.6, sites.shape)
    ) * spacing
    count = len(positions)
    charges = np.tile([0.5, -0.5], count // 2) if charged else None
    calls = {}
    info = dict(
        style="CoulSoft" if charged else "LJSoft",
        atoms=count,
        threads=os.getenv("OMP_NUM_THREADS"),
        endpoints=[0.2, 0.7],
    )
    for backend in backends:
        if backend == "openmm":
            from tools.openmm_oracle.pin_fep import context, mm, window

            info["openmm"] = mm.version.full_version
            start = perf_counter()
            ctx = context("CPU", positions, box, charges, 2, 0.5, sigma, cutoff, 0.5)
            calls[backend] = (window, (ctx, 0.2, 0.7))
        else:
            start = perf_counter()
            frame = molpy.Frame()
            frame.meta["units_style"] = "metal"
            frame.box = molpy.Box.cube(box)
            atoms = molpy.Block()
            for axis, column in zip("xyz", positions.T, strict=True):
                atoms.insert(axis, column.copy())
            atoms.insert("type_id", np.zeros(count, dtype=np.uint64))
            atoms.insert("atomic_number", np.full(count, 6, dtype=np.uint64))
            atoms.insert("mass", np.full(count, 12.0))
            if charged:
                atoms.insert("charge", charges.copy())
                pair = CoulSoft(cutoff, sigma, 0.5, 2)
            else:
                pair = LJSoft(0.5, sigma, cutoff, 0.5, 2)
            frame["atoms"] = atoms
            driver = SoftCorePerturbation(
                pair, NeighborList(cutoff, 1), units="metal", device=backend
            )
            calls[backend] = (driver.run, (frame, 0.2, 0.7))
        info[backend + "_setup_s"] = perf_counter() - start
    for repeat in range(6):
        for backend, (call, args) in calls.items():
            start = perf_counter()
            values = call(*args)
            elapsed = perf_counter() - start
            print(
                json.dumps(
                    dict(
                        info,
                        backend=backend,
                        repeat=repeat,
                        seconds=elapsed,
                        values=values,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backends", nargs="+", choices=("cpu", "cuda", "openmm"))
    parser.add_argument(
        "--lattice",
        choices=("sc", "fcc"),
        default="sc",
        help="simple cubic (46,656 sites, default) or face-centered cubic (16,384 sites)",
    )
    args = parser.parse_args()
    for charged in (False, True):
        compare(args.backends, charged, args.lattice)
