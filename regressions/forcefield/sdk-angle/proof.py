"""Compare both public SDK drivers with LAMMPS at the archived geometries."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import AngleSDK, Evaluate, MD, PairSDK
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList


def evaluate(case, driver, omit=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    count = len(case["types"])
    tags = np.arange(1, count + 1, dtype=np.int32)
    atoms.insert("tag", tags)
    atoms.insert("mass", np.ones(count))
    atoms.insert("type_id", np.array(case["types"], dtype=np.uint64))
    for axis, values in zip(
        "xyz", np.asarray(case["positions"], dtype=float).T, strict=True
    ):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms
    triples = np.array(case["triples"], dtype=np.uint64)
    for name, rows in (
        ("bonds", np.vstack((triples[:, :2], triples[:, 1:]))),
        ("angles", triples),
    ):
        block = molpy.Block()
        for axis, col in zip("ijk", rows.T):
            block.insert("atom" + axis, col.copy())
        block.insert(
            "type_id",
            np.arange(len(rows), dtype=np.uint64)
            if name == "angles"
            else np.zeros(len(rows), dtype=np.uint64),
        )
        frame[name] = block
    k, degrees, scales = np.asarray(case["params"]).T
    coeffs = {(i, j): (label, e, s) for i, j, label, e, s in case["coeffs"]}
    sim = driver(device="cpu", units="lj")
    if case["s13"]:
        label, e, s = coeffs[0, 0]
        assert label == "lj9_6"
        sim.set_evaluator(PairSDK(e, s, 2.5, special=[0, case["s13"], 1]))
        sim.set_neighbor(NeighborList(2.5, 0.3))
    sim.set_evaluator(
        AngleSDK(
            k.tolist(),
            np.deg2rad(degrees).tolist(),
            coeffs,
            (scales * 0 if omit else scales).tolist(),
        )
    )
    if driver is MD:
        sim.set_integrator(VelocityVerlet(0.002))
        sim.enable_profiling("off")
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], tags)
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[order]
    return np.r_[
        frame.meta["energy"],
        frame.meta["energy_angle"],
        frame.meta["energy_pair"],
        forces.ravel(),
        frame.meta["stress"],
    ]


if __name__ == "__main__":
    for line in Path(__file__).with_name("lammps.jsonl").read_text().splitlines():
        case = json.loads(line)
        ref = np.r_[
            case["energy"], case["angle"], case["pair"], case["forces"], case["virial"]
        ]
        nonzero = ref != 0
        bounds = np.where(nonzero, 1e-8 * abs(ref), 1e-12)
        if case["id"] in ("minimum", "above"):
            np.testing.assert_array_equal(ref, 0)
            bounds.fill(0)
        for driver in (Evaluate, MD):
            actual = evaluate(case, driver)
            error = abs(actual - ref)
            record = dict(
                id=case["id"],
                driver=driver.__name__,
                lammps=case["version"],
                values=actual.tolist(),
                max_relative=max(error[nonzero] / abs(ref[nonzero]), default=0),
            )
            if case["id"] == "combined":
                control = evaluate(case, driver, omit=True)
                record["omitted"] = control[0]
                if not abs(control[0] - ref[0]) > bounds[0]:
                    raise AssertionError("Omitted repulsion escaped detection")
            print(json.dumps(record, allow_nan=False), flush=True)
            np.testing.assert_array_less(
                error, np.nextafter(bounds, np.inf), err_msg=case["id"]
            )
