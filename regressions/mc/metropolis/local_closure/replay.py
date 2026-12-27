"""Pipe draws.cpp into this script for independent one-step stationary trials."""

import json
import math
import random
import sys
from collections import deque

import atomiverse as av
import molpy
import numpy as np

from pin import H, bonds, volume

COUNT = 16384


def within_gate(count, total, probability):
    return abs(count - total * probability) <= 5 * math.sqrt(
        total * probability * (1 - probability)
    )


def replay(parallel, draws):
    mover = av.ParallelRotationMove if parallel else av.ConRotMove
    path = list(range(6 if parallel else 8))
    det = [volume(parallel, s) for s in (H, -H)]
    p_plus = float(det[1] / sum(det))
    assert not within_gate(COUNT * (1 - p_plus), COUNT, p_plus)
    thresholds = [min(1.0, float(d / det[1 - i])) for i, d in enumerate(det)]
    endpoints = [
        np.cumsum(np.asarray([(4, 4, 4), *bonds(parallel, s)], dtype=float), axis=0)
        for s in (H, -H)
    ]
    n = len(endpoints[0])
    edges = np.arange(n - 1, dtype=np.uint32)
    energy = 0.75 * np.sum(
        (np.linalg.norm(np.diff(endpoints[0], axis=0), axis=1) - 1) ** 2
    )
    initial = random.Random(20261227 + parallel)
    attempts, accepts = [0, 0], [0, 0]
    final_plus = mismatches = 0
    max_position = max_energy = 0.0
    for _ in range(COUNT):
        i = int(initial.random() >= p_plus)
        seed, limit, u = draws[i].popleft()
        frame = molpy.Frame()
        frame.box = molpy.Box.cube(30.0)
        frame.meta["units_style"] = "lj"
        atoms, links = molpy.Block(), molpy.Block()
        for axis, values in zip("xyz", endpoints[i].T):
            atoms.insert(axis, values.copy())
        atoms.insert("mass", np.ones(n))
        links.insert("atomi", edges.copy())
        links.insert("atomj", edges + 1)
        links.insert("type_id", np.zeros_like(edges))
        frame["atoms"], frame["bonds"] = atoms, links
        mc = av.MC(1.0, seed, units="lj")
        mc.set_evaluator(av.BondHarmonic([0.75], [1.0]))
        mc.set_mover(mover([path, path], limit))
        steps = mc.run(frame, 1)
        assert steps == mc.attempts("displace") == 1
        accepted = mc.accepts("displace")
        attempts[i] += 1
        accepts[i] += accepted
        mismatches += accepted != (u < thresholds[i])
        j = i ^ accepted
        final_plus += j == 0
        xyz = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
        error = np.linalg.norm(xyz - endpoints[j], axis=1).max()
        assert error <= (1e-8 if accepted else 0)
        max_position = max(max_position, error)
        for value in (mc.current_energy(), frame.meta["energy"]):
            assert abs(value - energy) <= 1e-10
            max_energy = max(max_energy, abs(value - energy))
    print(
        json.dumps(
            dict(
                move=mover.__name__,
                attempts=attempts,
                accepts=accepts,
                mismatches=mismatches,
                final_plus=final_plus,
                p_plus=p_plus,
                max_position=max_position,
                max_energy=max_energy,
            )
        ),
        flush=True,
    )
    return (
        mismatches == 0
        and within_gate(final_plus, COUNT, p_plus)
        and all(within_gate(a, n, p) for a, n, p in zip(accepts, attempts, thresholds))
    )


if __name__ == "__main__":
    streams = [[deque(), deque()] for _ in range(2)]
    for line in sys.stdin:
        seed, signed_limit, uniform = line.split()
        limit = float(signed_limit)
        streams[int(seed) % 2][int(limit > 0)].append(
            (int(seed), abs(limit), float(uniform))
        )
    results = [replay(parallel, streams[parallel]) for parallel in (False, True)]
    if not all(results):
        sys.exit("Local closure decision or population gate failed")
