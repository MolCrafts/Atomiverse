"""Time independent replays of the public NVT translation chain."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter

import molpy
import numpy as np
from nvt_python import chain


def lattice(atoms):
    # Same x-fastest simple cubic start as python/tests/test_mc.py.
    length = (atoms / 0.8) ** (1 / 3)
    side = round(atoms ** (1 / 3))
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(length)
    block = molpy.Block()
    for axis, indices in zip("xyz", np.indices((side,) * 3)[::-1]):
        block.insert(axis, (indices.ravel() + 0.5) * (length / side))
    block.insert("mass", np.full(atoms, 39.948))
    block.insert("atomic_number", np.full(atoms, 18, dtype=np.uint32))
    frame["atoms"] = block
    return frame


def replay(run, atoms, trials):
    frame = lattice(atoms)

    mc = chain(seed=290417, delta=0.08)
    mc.run(frame, 0)
    start = perf_counter()
    completed = mc.run(frame, trials)
    elapsed = perf_counter() - start
    if completed != trials or mc.attempts() != trials or mc.n_atoms() != atoms:
        raise RuntimeError(f"Run {run} did not complete the requested NVT workload")
    return dict(
        run=run,
        atoms=atoms,
        trials=completed,
        attempts=mc.attempts(),
        accepts=mc.accepts(),
        acceptance_ratio=mc.acceptance_ratio(),
        t_s=elapsed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", type=int, required=True)
    parser.add_argument("--trials", type=int, required=True)
    parser.add_argument("--repeat", type=int, required=True)
    args = parser.parse_args()
    if min(args.atoms, args.trials, args.repeat) < 1:
        parser.error("atoms, trials and repeat must be positive")
    if round(args.atoms ** (1 / 3)) ** 3 != args.atoms:
        parser.error("atoms must be a perfect cube for the simple cubic start")

    with ProcessPoolExecutor(max_workers=args.repeat) as pool:
        runs = [
            pool.submit(replay, i + 1, args.atoms, args.trials)
            for i in range(args.repeat)
        ]
        for result in as_completed(runs):
            print(json.dumps(result.result()), flush=True)
