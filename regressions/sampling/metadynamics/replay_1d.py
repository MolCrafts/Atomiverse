"""Replay the finite distance decks through the public Python MD binding."""

import json
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import molpy
import numpy as np
from check_1d import check

import atomiverse as av


def replay(rows):
    for (gamma, pace), group in groupby(rows, itemgetter("gamma", "pace")):
        frame = molpy.Frame()
        frame.box = molpy.Box.cube(20.0)
        frame.meta["units_style"] = "metal"
        bias = av.Metadynamics1D(av.DistanceCV(1, 2), 0.1, 0.2, 300, gamma, pace)
        md = av.MD(units="metal")
        md.set_integrator(av.VelocityVerlet(0.0))
        md.set_evaluator(bias)
        for row in group:
            atoms = molpy.Block()
            atoms.insert("tag", np.array([1, 2], dtype=np.int32))
            atoms.insert("mass", np.ones(2))
            for axis, delta in zip("xyz", row["displacement"], strict=True):
                atoms.insert(axis, np.array([4.0, 4.0 + float(delta)]))
                atoms.insert("v" + axis, np.zeros(2))
            frame["atoms"] = atoms
            md.run(frame, 1)
            yield [
                bias.n_hills(),
                bias.last_cv(),
                bias.last_bias_energy(),
                frame.meta["energy"],
                *(frame["atoms"]["f" + axis][i] for i in range(2) for axis in "xyz"),
            ]


if __name__ == "__main__":
    pins = [
        json.loads(line)
        for line in Path(__file__).with_name("pin_1d.jsonl").read_text().splitlines()
    ]
    check(pins, replay(pins))
    print(f"Passed {len(pins)} Python MD samples")
