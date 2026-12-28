"""Replay the scalar Green-function pins through both public entry points."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def compare(case, direct):
    rows = np.asarray(case["rows"], dtype=float)
    frame = molpy.Frame()
    frame.meta["units_style"] = case["units"]
    frame.box = molpy.Box.cube(30)
    atoms = molpy.Block()
    tags = np.arange(len(rows), 0, -1, dtype=np.int32)
    atoms.insert("tag", tags.copy())
    atoms.insert("charge", rows[:, 0].copy())
    for key, col in zip("xyz", (rows[:, 1:] + case["center"]).T, strict=True):
        atoms.insert(key, col.copy())
    frame["atoms"] = atoms
    pb = av.PbSphere(
        case["center"],
        case["radius"],
        case["solute_dielectric"],
        case["solvent_dielectric"],
        case["kappa"],
        case["orders"][0],
    )
    if direct:
        av.Evaluate(units=case["units"]).set_evaluator(pb).run(frame)
    else:
        av.single_point(frame, pb)
    out = frame["atoms"]
    np.testing.assert_array_equal(out["tag"], tags)
    forces = np.column_stack([out[key] for key in ("fx", "fy", "fz")])
    actual = np.r_[frame.meta["energy"], forces.ravel(), frame.meta["stress"]]
    expected = np.r_[case["energy"], case["forces"], case["virial"]]
    np.testing.assert_allclose(
        actual, expected, rtol=1e-8, atol=0, equal_nan=False, err_msg=case["name"]
    )
    nz = expected != 0
    return np.max(np.abs((actual[nz] - expected[nz]) / expected[nz]), initial=0)


if __name__ == "__main__":
    cases = Path(__file__).with_name("reference.jsonl").read_text().splitlines()
    for line in cases:
        case = json.loads(line)
        print(
            json.dumps(
                dict(
                    case=case["name"],
                    kappa=case["kappa"],
                    solvent=case["solvent_dielectric"],
                    evaluate=compare(case, True),
                    single_point=compare(case, False),
                )
            )
        )
