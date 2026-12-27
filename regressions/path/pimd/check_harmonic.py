"""Replay the analytic pins through the public Pimd Frame interface."""

import argparse
import json
import math
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse.path import Pimd


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
device = parser.parse_args().device


def draw(case, seed, blocks=2):
    frame = molpy.Frame()
    frame.meta["units_style"] = case["units"]
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("mass", np.array([case["mass"]], dtype=float))
    for axis, x, v in zip("xyz", case["x"], case["v"]):
        atoms.insert(axis, np.array([x]))
        atoms.insert("v" + axis, np.array([v]))
    frame["atoms"] = atoms
    polymer = Pimd(
        case["p"],
        case["temperature"],
        case["dt"],
        3,
        seed,
        case["trap"],
        units=case["units"],
        device=device,
    )
    polymer.run(frame, blocks)
    return polymer, frame


def recurrence(case, perturb=False):
    # Rg² has a constant and a harmonic at twice each distinct internal frequency.
    poly = [-1.0, 1.0]
    for j in range(1, case["p"] // 2 + 1):
        c = case["transfer"][j][0]
        if perturb and j == 1:
            c = math.cos(math.acos(c) + 0.1)
        new = [0.0] * (len(poly) + 2)
        for i, a in enumerate(poly):
            new[i] += a
            new[i + 1] -= 2 * (2 * c * c - 1) * a
            new[i + 2] += a
        poly = new
    return poly


def relative(actual, expected, tol):
    error = abs(actual / expected - 1)
    if not error <= tol:
        raise AssertionError((actual, expected, error))
    return error


def reject(actual, wrong, tol):
    try:
        relative(actual, wrong, tol)
    except AssertionError:
        return
    raise AssertionError("negative control accepted")


for line in Path(__file__).with_name("analytic.jsonl").read_text().splitlines():
    case = json.loads(line)
    tol = case["rtol"]
    polymer, frame = draw(case, case["seed"])
    assert polymer.n_beads_count() == case["p"]
    errors = [relative(polymer.spring_constant(), case["spring"], tol)]
    reject(polymer.spring_constant(), case["spring"] * 1.01, tol)
    if not case["trap"]:
        free = polymer.free_particle_rg2_analytic()
        errors.append(relative(free, case["mean"], tol))
        reject(
            free, case["mean"] / (case["constants"]["boltz"] * case["temperature"]), tol
        )
    zero_bound = (
        64 * sys.float_info.epsilon * case["p"] * max(1.0, *map(abs, case["x"]))
    )
    centroid = [float(frame["atoms"][axis][0]) for axis in "xyz"]
    for axis, expected in zip("xyz", case["centroid"]):
        actual = float(frame["atoms"][axis][0])
        if expected:
            errors.append(relative(actual, expected, tol))
        else:
            zero_error = abs(actual)
            assert zero_error <= zero_bound
    assert centroid[2] == frame["atoms"]["vz"][0] == 0
    series = [polymer.radius_of_gyration_sq()]
    coefficients = recurrence(case)
    for _ in coefficients:
        polymer.run(frame, 2)
        series.append(polymer.radius_of_gyration_sq())
    whole, end = draw(case, case["seed"], 2 * len(series))
    final = [float(frame["atoms"][axis][0]) for axis in "xyz"]
    for axis, actual in zip("xyz", final):
        expected = float(end["atoms"][axis][0])
        if expected:
            errors.append(relative(actual, expected, tol))
        else:
            assert actual == 0
    assert final[2] == end["atoms"]["vz"][0] == frame["atoms"]["vz"][0] == 0
    errors.append(relative(series[-1], whole.radius_of_gyration_sq(), tol))
    assert max(series) > min(series)
    for start in (0, 1):
        predicted = -math.fsum(a * r for a, r in zip(coefficients[:-1], series[start:]))
        errors.append(relative(series[start + len(coefficients) - 1], predicted, tol))
    reject(
        series[len(coefficients) - 1],
        -math.fsum(a * r for a, r in zip(recurrence(case, True)[:-1], series)),
        tol,
    )
    count = case["samples"]
    mean = (
        series[0]
        + math.fsum(
            draw(case, case["seed"] + i)[0].radius_of_gyration_sq()
            for i in range(1, count)
        )
    ) / count
    lo, hi = case["bounds"]
    assert lo <= mean <= hi, (mean, lo, hi)
    print(
        json.dumps(
            dict(
                device=device,
                centroid=centroid,
                final=final,
                spring=polymer.spring_constant(),
                free=polymer.free_particle_rg2_analytic(),
                series=series,
                beads=polymer.n_beads_count(),
                samples=count,
                mean=mean,
                bounds=[lo, hi],
                worst_relative=max(errors),
                zero_error=zero_error,
                zero_bound=zero_bound,
                controls_rejected=["spring", "phase"]
                + ([] if case["trap"] else ["beta"]),
            )
        ),
        flush=True,
    )
