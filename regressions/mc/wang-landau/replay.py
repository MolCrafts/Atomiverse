"""Check Wang–Landau exchanges against the exact pin through public MC."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import atomiverse as av
import molpy
import numpy as np

PIN = json.loads(Path(__file__).with_name("pin.jsonl").read_text())


def chain(seed, *, high=False, pairs=None, window=PIN["window"], **schedule):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(10.0)
    atoms = molpy.Block()
    sites = np.array(PIN["sites"], dtype=float)
    if high:
        sites[[0, 1]] = sites[[1, 0]]
    for i, axis in enumerate("xyz"):
        atoms.insert(axis, sites[:, i].copy())
        atoms.insert("i" + axis, np.zeros(3, dtype=np.int32))
    atoms.insert("mass", np.ones(3))
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    atoms.insert("charge", np.array(PIN["charges"], dtype=float))
    frame["atoms"] = atoms
    mc = av.MC(seed=seed, units="metal")
    mc.set_wang_landau(*window, 2, **schedule)
    mc.set_mover(av.AtomIdentityExchangeMove(pairs=pairs or PIN["pairs"]))
    mc.set_evaluator(av.FixEfield(*PIN["field"]))
    return mc, frame


def check_state(mc, frame, sites, attempts, accepts, occupied):
    assert (mc.attempts(), mc.accepts()) == (attempts, accepts)
    assert mc.wang_landau_current_bin == occupied
    for energy in (mc.current_energy(), frame.meta["energy"]):
        assert abs(energy - sites[0][0]) <= PIN["tolerance"]
    for i, axis in enumerate("xyz"):
        np.testing.assert_array_equal(frame["atoms"][axis], np.array(sites)[:, i])
        np.testing.assert_array_equal(frame["atoms"]["i" + axis], 0)


def deterministic():
    # The analytic initial energy is exactly the midpoint in each window.
    for bins, radius in ((22, 25), (44, 25), (8198, 5 * 2**50)):
        mc, frame = chain(42)
        mc.set_wang_landau(1 - radius, 1 + radius, bins)
        mc.run(frame, 0)
        assert mc.current_energy() == 1 and mc.wang_landau_current_bin == bins // 2

    sites = PIN["sites"]
    swapped = [sites[1], sites[0], sites[2]]
    mc, frame = chain(42, window=PIN["excluded"][::2], pairs=[(1, 2)])
    mc.run(frame, 0)
    check_state(mc, frame, sites, 0, 0, 1)
    assert mc.wang_landau_histogram == [0, 0]
    mc.run(frame, 1)
    check_state(mc, frame, sites, 1, 0, 1)
    assert mc.wang_landau_histogram == PIN["rejected"]["histogram"]
    assert mc.wang_landau_log_dos == PIN["rejected"]["log_dos"]

    mc, frame = chain(42, high=True, pairs=[(2, 3)])
    mc.run(frame, 1)
    check_state(mc, frame, [sites[1], sites[2], sites[0]], 1, 1, 1)
    assert mc.wang_landau_histogram == PIN["same_bin"]["histogram"]
    assert mc.wang_landau_log_dos == PIN["same_bin"]["log_dos"]

    mc, frame = chain(
        42, window=PIN["edges"][::2], pairs=[(1, 2)], interval=2, terminal=0.5
    )
    mc.run(frame, 0)
    check_state(mc, frame, sites, 0, 0, 0)
    for step in (1, 2, 3):
        mc.run(frame, 1)
        check_state(mc, frame, swapped if step % 2 else sites, step, step, step % 2)
        expected = PIN["same_bin" if step == 1 else "refined"]
        assert mc.wang_landau_histogram == expected["histogram"]
        assert mc.wang_landau_log_dos == expected["log_dos"]
    assert (
        mc.wang_landau_complete and mc.wang_landau_log_factor == PIN["refined"]["gamma"]
    )
    print(json.dumps(dict(deterministic="passed")), flush=True)


def estimate(seed, growth):
    mc, frame = chain(seed, min_log_growth=growth)
    while not mc.wang_landau_complete and mc.attempts() < 200000:
        mc.run(frame, 100)
    assert mc.wang_landau_complete and mc.wang_landau_refinements == 16, seed
    low, high = mc.wang_landau_log_dos
    return dict(seed=seed, trials=mc.attempts(), gap=high - low)


def qualify(batch):
    start, visits = batch
    results = []
    for seed in range(start, start + 500):
        mc, frame = chain(seed, high=True, initial=PIN["gap"])
        for occupied in visits:
            mc.run(frame, 1)
            if mc.wang_landau_current_bin != occupied:
                break
        else:
            mc.run(frame, 1)
            results.append((seed, mc.wang_landau_current_bin))
    return results


def conditional(pool, start, visits, probability):
    qualified = []
    pos = start
    while len(qualified) < PIN["chains"]:
        batches = [(pos + i * 500, visits) for i in range(8)]
        for batch in pool.map(qualify, batches):
            qualified.extend(batch)
        pos += 4000
    sample = qualified[: PIN["chains"]]
    hits = sum(high for _, high in sample)
    frequency = hits / len(sample)
    print(
        json.dumps(
            dict(
                visits=visits,
                first_seed=start,
                last_seed=sample[-1][0],
                generated=pos - start,
                qualified=len(qualified),
                used=len(sample),
                hits=hits,
                frequency=frequency,
                expected=probability,
            )
        ),
        flush=True,
    )
    assert abs(frequency - probability) <= PIN["frequency_error"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--flatness-only",
        action="store_true",
        help="Reproduce premature refinement with no minimum stage length",
    )
    args = parser.parse_args()
    growth = 0 if args.flatness_only else 1
    deterministic()
    if args.deterministic:
        raise SystemExit
    mc, frame = chain(42, min_log_growth=growth)
    mc.run(frame, 0)
    start = perf_counter()
    mc.run(frame, 200000)
    print(
        json.dumps(dict(atoms=3, trials=mc.attempts(), seconds=perf_counter() - start)),
        flush=True,
    )
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(estimate, range(1, 65), [growth] * 64))
        successes = sum(abs(r["gap"] - PIN["gap"]) <= PIN["gap_error"] for r in records)
        print(
            json.dumps(
                dict(records=records, successes=successes, min_log_growth=growth)
            ),
            flush=True,
        )
        assert successes >= PIN["successes"]
        conditional(pool, 1000, [0], float(Fraction(PIN["proposal"][0][1])))
        conditional(pool, 1000000, [1, 1, 0], float(Fraction(PIN["transition"][0][1])))
