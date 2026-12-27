"""Replay the archived OpenMM windows with the public Atomiverse API."""

import argparse
import json
import math
from pathlib import Path

import molpy
import numpy as np
from atomiverse import Evaluate, NeighborList, SoftCorePerturbation
from atomiverse.potentials.pair import CoulSoft, LJSoft


def published(frame):
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    return [
        float(frame.meta["energy"]),
        *forces[np.argsort(atoms["tag"])].ravel().tolist(),
        *frame.meta["stress"],
    ]


def replay(case, device):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(case["box"])
    atoms = molpy.Block()
    for axis, column in zip(
        "xyz", np.array(case["positions"], dtype=float).T, strict=True
    ):
        atoms.insert(axis, column.copy())
    atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
    atoms.insert("atomic_number", np.full(2, 6, dtype=np.uint64))
    atoms.insert("tag", np.arange(2, dtype=np.int32))
    atoms.insert("mass", np.full(2, 12.0))
    rc, sigma, alpha, p = (case[key] for key in ("cutoff", "sigma", "alpha", "power"))
    if case["charges"] is None:
        pair = LJSoft(case["epsilon"], sigma, rc, alpha, p)
    else:
        atoms.insert("charge", np.array(case["charges"], dtype=float))
        pair = CoulSoft(rc, sigma, alpha, p)
    frame["atoms"] = atoms
    window = SoftCorePerturbation(
        pair, NeighborList(rc, 1), units="metal", device=device
    )
    result = window.run(frame, case["a"], case["b"])
    for field, value, pin in zip(result._fields, result, case["values"], strict=True):
        if not math.isfinite(value) or abs(value - pin) > 1e-8 * abs(pin):
            raise AssertionError((case["case"], field, value, pin))
    state = published(frame)
    del window
    single = Evaluate(device=device, units="metal")
    single.set_neighbor(NeighborList(rc, 1))
    single.set_evaluator(pair)
    single.run(frame)
    np.testing.assert_allclose(
        state, published(frame), rtol=1e-9, atol=0, equal_nan=False
    )
    assert np.all(np.isfinite(state))
    print(
        json.dumps(
            {"case": case["case"], "device": device, "values": result, "frame": state},
            allow_nan=False,
        )
    )
    return [*result, *state]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    records = (
        Path(__file__).with_name("REFERENCE.md").read_text().split("```jsonl\n")[1]
    )
    for line in records.split("\n```")[0].splitlines():
        case = json.loads(line)
        cpu = replay(case, "cpu")
        if args.device == "cuda":
            np.testing.assert_allclose(
                replay(case, "cuda"), cpu, rtol=1e-9, atol=0, equal_nan=False
            )
