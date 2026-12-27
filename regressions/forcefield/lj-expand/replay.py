"""Replay the LAMMPS dimers through public MD at step zero."""

import argparse
import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def evaluate(record, control):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(2, dtype=np.int32))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
    for axis, start, end in zip(
        "xyz", [record["origin"], 4, 4], record["end"], strict=True
    ):
        atoms.insert(axis, np.array([start, end], dtype=float))
    frame["atoms"] = atoms
    eps, sigma, delta, cutoff, shift = record["params"]
    if control:
        delta = 0
    sim = av.MD(device="cpu", units="lj")
    sim.set_integrator(av.VelocityVerlet(0.001))
    sim.set_neighbor(av.NeighborList(cutoff + delta, 0.3))
    sim.set_evaluator(av.PairLJExpand(eps, sigma, delta, cutoff, shift))
    sim.run(frame, 0)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], [0, 1])
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    return np.r_[frame.meta["energy"], forces[order].ravel(), frame.meta["stress"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-delta", action="store_true")
    args = parser.parse_args()
    pins = Path(__file__).with_name("lammps.jsonl").read_text().splitlines()
    for index, line in enumerate(pins):
        pin = json.loads(line)
        values = evaluate(pin, args.zero_delta)
        ref = np.asarray(pin["values"])
        np.testing.assert_allclose(values, ref, rtol=1e-8, atol=0, equal_nan=False)
        if pin["params"][-1]:
            shifted = values
        else:
            np.testing.assert_array_equal(values[1:], shifted[1:])
        nonzero = ref != 0
        error = np.abs((values[nonzero] - ref[nonzero]) / ref[nonzero])
        print(
            json.dumps(
                dict(case=index, values=values.tolist(), max_rel=error.max(initial=0))
            )
        )
