"""Pipe draws.cpp here. Each trial starts from an independent pinned state."""

import json
import math
import random
import sys
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def trial(case, i, k, draw):
    seed, limit, choices = draw
    side, other = case["sides"][i], case["sides"][1 - i]
    state = side[k]
    xyz = np.array(state["points"])
    n = len(xyz)
    box = 2.006 if case["name"] == "images" else 30.0
    coords = xyz % box
    flags = np.floor(xyz / box).astype(np.int32)
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(box)
    frame.meta["units_style"] = "lj"
    atoms, links = molpy.Block(), molpy.Block()
    for axis, values, img in zip("xyz", coords.T, flags.T):
        atoms.insert(axis, values.copy())
        atoms.insert("i" + axis, img.copy())
    atoms.insert("mass", np.ones(n))
    edges = np.arange(n - 1, dtype=np.uint32)
    links.insert("atomi", edges.copy())
    links.insert("atomj", edges + 1)
    links.insert("type_id", np.zeros_like(edges))
    frame["atoms"], frame["bonds"] = atoms, links
    mc = av.MC(1.0, seed, units="lj")
    if case["name"] == "asymmetric":
        angle = molpy.Block()
        for key, v in zip(("atomi", "atomj", "atomk", "type_id"), (0, 1, 3, 0)):
            angle.insert(key, np.array([v], dtype=np.uint32))
        frame["angles"] = angle
        mc.set_evaluator(av.AngleCosine([1.0]))
    else:
        mc.set_evaluator(av.BondHarmonic([0.75], [1.0]))
    cls = av.ParallelRotationMove if case["parallel"] else av.ConRotMove
    move = cls([list(range(n))] * 2, limit, all_roots=True)
    mc.set_mover(move)
    assert mc.run(frame, 1) == mc.attempts() == 1
    actual = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
    images = np.column_stack([frame["atoms"]["i" + axis] for axis in "xyz"])
    accepted = mc.accepts("displace")
    if not accepted:
        assert np.array_equal(coords, actual) and np.array_equal(flags, images)
    if case["name"] in ("empty", "tangent"):
        assert mc.attempts("displace") == 0 and move.log_proposal_ratio is None
        return
    j, u = choices[len(other)]
    target = other[j]
    context = (case["name"], seed, i, k, j)
    assert (move.forward_count, move.reverse_count) == (len(other), len(side)), (
        context,
        move.forward_count,
        move.reverse_count,
    )
    ratio = math.exp(move.log_proposal_ratio)
    error = abs(ratio / state["ratios"][j] - 1)
    assert error <= 1e-9, (context, ratio, state["ratios"][j], error)
    probability = min(
        1.0, state["ratios"][j] * math.exp(state["energy"] - target["energy"])
    )
    assert abs(state["pi"] * probability / len(other) - target["flux"][k]) < 1e-13
    assert accepted == (u < probability), context
    final = target if accepted else state
    delta = actual + box * images - np.array(final["points"])
    pos = np.linalg.norm(delta, axis=1).max()
    assert pos <= 1e-8, (context, pos)
    for gap in (1, 2):

        def distances(p):
            return np.linalg.norm(p[gap:] - p[:-gap], axis=1)

        assert np.max(np.abs(distances(actual + box * images) - distances(xyz))) <= 1e-8
    energy = max(
        abs(v - final["energy"]) for v in (mc.current_energy(), frame.meta["energy"])
    )
    assert energy <= 1e-10, (context, energy)
    return (1 - i, j) if accepted else (i, k), (error, pos, energy)


def replay(case, streams):
    name = case["name"]
    if name in ("empty", "tangent"):
        trial(case, 0, 0, streams[0][0])
        print(json.dumps(dict(name=name, invalid=True)), flush=True)
        return
    states = []
    weights = []
    maximum = np.zeros(3)
    for i, side in enumerate(case["sides"]):
        n = case["counts"][1 - i]
        for k, r in enumerate(side):
            states.append((i, k))
            weights.append(r["pi"])
            assert abs(r["pi"] - sum(r["flux"]) - r["self_flux"]) < 1e-14
            for j in range(n):
                # Check every intervening rejection too. Never inspect u to
                # choose a seed. Keep going to check the accepted endpoint.
                for draw in streams[i]:
                    if draw[2][n][0] != j:
                        continue
                    final, errors = trial(case, i, k, draw)
                    maximum = np.maximum(maximum, errors)
                    if final == (1 - i, j):
                        break
                else:
                    raise AssertionError(("unseen endpoint", name, i, k, j))
    count = (
        16384
        if name in ("local", "parallel", "asymmetric") and "--quick" not in sys.argv
        else 0
    )
    draws = list(map(iter, streams))
    observed = dict.fromkeys(states, 0)
    for i, k in random.Random(20261227).choices(states, weights, k=count):
        final, errors = trial(case, i, k, next(draws[i]))
        observed[final] += 1
        maximum = np.maximum(maximum, errors)
    print(
        json.dumps(
            dict(
                name=name,
                counts=case["counts"],
                max_errors=maximum.tolist(),
                frequencies=list(observed.values()),
            )
        ),
        flush=True,
    )
    for actual, p in zip(observed.values(), weights):
        assert abs(actual - count * p) <= 5 * math.sqrt(count * p * (1 - p))


if __name__ == "__main__":
    streams = [[], []]
    for line in sys.stdin:
        seed, angle, *rest = line.split()
        values = iter(rest)
        choices = {
            n: (int(next(values)), float(next(values))) for n in (2, 7, 8, 9, 10)
        }
        streams[int(float(angle) > 0)].append((int(seed), abs(float(angle)), choices))
    for line in Path(__file__).with_name("pins.jsonl").read_text().splitlines():
        replay(json.loads(line), streams)
