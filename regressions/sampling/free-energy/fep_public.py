"""Replay the archived OpenMM windows with the public Atomiverse API."""

import json
import math
from pathlib import Path

import molpy
import numpy as np
from atomiverse import NeighborList, SoftCorePerturbation
from atomiverse.potentials.pair import CoulSoft, LJSoft


def replay(case):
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
    atoms.insert("mass", np.full(2, 12.0))
    rc, sigma, alpha, p = (case[key] for key in ("cutoff", "sigma", "alpha", "power"))
    if case["charges"] is None:
        pair = LJSoft(case["epsilon"], sigma, rc, alpha, p)
    else:
        atoms.insert("charge", np.array(case["charges"], dtype=float))
        pair = CoulSoft(rc, sigma, alpha, p)
    frame["atoms"] = atoms
    window = SoftCorePerturbation(pair, NeighborList(rc, 1), units="metal")
    result = window.run(frame, case["a"], case["b"])
    for field, value, pin in zip(result._fields, result, case["values"], strict=True):
        if not math.isfinite(value) or abs(value - pin) > 1e-8 * abs(pin):
            raise AssertionError((case["case"], field, value, pin))
    print(json.dumps({"case": case["case"], "values": result}, allow_nan=False))


if __name__ == "__main__":
    records = (
        Path(__file__).with_name("REFERENCE.md").read_text().split("```jsonl\n")[1]
    )
    for line in records.split("\n```")[0].splitlines():
        replay(json.loads(line))
