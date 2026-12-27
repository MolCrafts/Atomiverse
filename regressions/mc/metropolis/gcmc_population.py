"""Replay the two shifted LJ vapor pins and translation-only controls."""

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import molpy
import numpy as np
from atomiverse.montecarlo import GCMC, InsertDeleteMove, MoveSelector, TranslateMove
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

# z*, seed, total chemical potential, second-order population, third-term allowance
# from gcmc_population_pin.py and the archived gcmc_lj.cpp seeds.
PINS = (
    (0.010, 97, -4383.740748487518, 17.895211939098658, 0.041068330079159054),
    (0.030, 98, -4185.990536527259, 57.37690745188791, 1.1088449121372943),
)
SIGMA = 3.4
MASS = 39.948
CUTOFF = 2.5 * SIGMA
EQUILIBRATION = 50_000
BLOCKS = 40_000
STRIDE = 10


def replay(pin, control):
    activity, seed, mu, prediction, allowance = pin
    initial = math.floor(0.8 * prediction)
    side = 1
    while side**3 < initial:
        side += 1
    length = 12 * SIGMA
    atoms = molpy.Block()
    # Preserve the archived x-fastest lattice order.
    sites = np.unravel_index(np.arange(initial), (side,) * 3, order="F")
    for axis, index in zip("xyz", sites, strict=True):
        atoms.insert(axis, (index + 0.5) * (length / side))
    atoms.insert("mass", np.full(initial, MASS))
    atoms.insert("type_id", np.ones(initial, dtype=np.uint32))
    atoms.insert("atomic_number", np.full(initial, 18, dtype=np.uint32))
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(length)

    sim = GCMC(180.0, mu, MASS, seed, units="lj")
    sim.set_evaluator(LJCut(120.0, SIGMA, CUTOFF))
    sim.set_neighbor(NeighborList(CUTOFF, 1.0))
    translation = TranslateMove(0.4 * SIGMA)
    if control:
        sim.set_mover(translation)
    else:
        sim.set_mover(
            MoveSelector().add(translation, 0.5).add(InsertDeleteMove(1, 18, MASS), 0.5)
        )

    start = time.perf_counter()
    if sim.run(frame, EQUILIBRATION) != EQUILIBRATION:
        raise RuntimeError("Incomplete equilibration")
    total = squares = 0
    for block in range(BLOCKS):
        if sim.run(frame, STRIDE) != STRIDE:
            raise RuntimeError(f"Incomplete sampling block {block}")
        n = sim.n_atoms()
        total += n
        squares += n * n
    elapsed = time.perf_counter() - start
    attempts = sim.attempts()
    if attempts != EQUILIBRATION + BLOCKS * STRIDE:
        raise RuntimeError("Cumulative trial count disagrees with run budgets")

    mean = total / BLOCKS
    variance = squares / BLOCKS - mean**2
    se = math.sqrt(variance / BLOCKS) * math.sqrt(1 + mean / STRIDE)
    tolerance = 5 * se + allowance
    error = abs(mean - prediction)
    exchange = {
        verb: {
            "attempts": sim.attempts(verb),
            "accepts": sim.accepts(verb),
            "ratio": sim.acceptance_ratio(verb),
        }
        for verb in ("insert", "delete")
    }
    passed = error <= tolerance and all(v["ratio"] > 0.01 for v in exchange.values())
    if control and (
        mean != initial
        or variance != 0
        or error <= tolerance
        or any(any(counts.values()) for counts in exchange.values())
    ):
        raise RuntimeError("Translation control did not isolate a frozen population")
    return {
        "z_star": activity,
        "seed": seed,
        "mu": mu,
        "control": control,
        "initial": initial,
        "attempts": attempts,
        "accepts": sim.accepts(),
        "mean": mean,
        "variance": variance,
        "se": se,
        "prediction": prediction,
        "error": error,
        "allowance": allowance,
        "tolerance": tolerance,
        **exchange,
        "passed": passed,
        "t_s": elapsed,
    }


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        chains = [
            pool.submit(replay, pin, control)
            for pin in PINS
            for control in (False, True)
        ]
        failed = False
        for chain in chains:
            result = chain.result()
            print(json.dumps(result, allow_nan=False), flush=True)
            failed |= result["passed"] == result["control"]
        if failed:
            raise SystemExit("Unexpected GCMC population verdict")
