"""Replay independent local PILE draws through the public Frame interface."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.path import Pimd


def check(case):
    n = case.get("atoms", 1)
    samples = case["samples"]
    positions = np.empty((samples, 3, n))
    radii = np.empty((samples, 2))
    for i in range(samples):
        frame = molpy.Frame()
        frame.meta["units_style"] = case["units"]
        frame.box = molpy.Box.cube(20.0)
        atoms = molpy.Block()
        atoms.insert("mass", np.full(n, case["mass"], dtype=float))
        for axis, x, v in zip("xyz", case["x"], case["v"]):
            atoms.insert(axis, np.full(n, x))
            atoms.insert("v" + axis, np.full(n, v))
        frame["atoms"] = atoms
        polymer = Pimd(
            case["p"],
            case["temperature"],
            case["interval"],
            1,
            case["seed"] + i,
            case["trap"],
            units=case["units"],
        )
        polymer.set_local_pile(case["tau_centroid"])
        polymer.run(frame, 1)
        positions[i] = [frame["atoms"][k] for k in "xyz"]
        radii[i, 0] = polymer.radius_of_gyration_sq()
        polymer.run(frame, 2)
        radii[i, 1] = polymer.radius_of_gyration_sq()

    variance = case["position_var"]
    products = np.prod(radii - case["mean"], axis=1)
    errors = dict(
        centroid_mean=np.max(
            abs(positions.mean(axis=0) - np.array(case["centroid"])[:, None])
        )
        / np.sqrt(variance / samples),
        centroid_variance=np.max(abs(positions.var(axis=0, ddof=1) - variance))
        / (variance * np.sqrt(2 / (samples - 1))),
        radius_mean=abs(radii[:, 0].mean() - case["mean"])
        / np.sqrt(case["radius_var"] / samples),
        covariance=abs(products.mean() - case["covariance"])
        / (products.std(ddof=1) / np.sqrt(samples)),
    )
    print(
        json.dumps(
            dict(
                beads=case["p"],
                atoms=n,
                samples=samples,
                dt=case["interval"],
                radius_mean=radii[:, 0].mean(),
                covariance=products.mean(),
                standard_errors=errors,
            )
        ),
        flush=True,
    )
    for name, error in errors.items():
        if not error <= case["inputs"]["standard_errors"]:
            raise AssertionError((name, error))


if __name__ == "__main__":
    for line in Path(__file__).with_name("pile.jsonl").read_text().splitlines():
        check(json.loads(line))
