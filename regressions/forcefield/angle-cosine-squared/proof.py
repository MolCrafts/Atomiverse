"""Compare local public Evaluate and MD step zero with the LAMMPS pins."""

import argparse
import json
import os
from pathlib import Path

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.potentials.angle import CosineSquared


def evaluate(case, driver, device, scale=1.0, swap=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = case["units"]
    frame.box = molpy.Box.cube(float(case["side"]))
    atoms = molpy.Block()
    for axis, values in zip(
        "xyz", np.asarray(case["positions"], dtype=float).T, strict=True
    ):
        atoms.insert(axis, values.copy())
    atoms.insert("tag", np.asarray(case["tags"], dtype=np.int32))
    atoms.insert("type_id", np.asarray(case["types"], dtype=np.uint64))
    atoms.insert("mass", np.ones(len(case["tags"])))
    frame["atoms"] = atoms
    angles = molpy.Block()
    rows = np.arange(len(case["tags"]) - 2, dtype=np.uint64)
    for i, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, rows + i)
    angles.insert("type_id", rows[::-1].copy() if swap else rows)
    frame["angles"] = angles

    stiffness, degrees = np.atleast_2d(case["params"]).T
    sim = driver(device=device, units="metal")
    sim.set_evaluator(
        CosineSquared((scale * stiffness).tolist(), np.deg2rad(degrees).tolist())
    )
    if driver is MD:
        from atomiverse.md.integrator import VelocityVerlet

        sim.set_integrator(VelocityVerlet(0.001))
        if device == "cuda":
            sim.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    tags = np.asarray(atoms["tag"])
    order = np.argsort(tags)
    np.testing.assert_array_equal(tags[order], case["tags"])
    return {
        "energy": float(frame.meta["energy"]),
        "forces": np.column_stack(
            [np.asarray(atoms[k])[order] for k in ("fx", "fy", "fz")]
        ).tolist(),
        "virial": np.asarray(frame.meta["stress"]).tolist(),
    }


def compare(case, result, rtol=1e-8):
    for key, value in result.items():
        ref = np.asarray(case[key])
        got = np.asarray(value)
        if (
            got.shape != ref.shape
            or not np.isfinite(got).all()
            or not np.isfinite(ref).all()
        ):
            raise AssertionError((case["id"], key, got, ref))
        if case["id"] == "cosine/squared-equilibrium":
            np.testing.assert_equal(got, np.zeros_like(ref))
        tolerance = np.where(ref == 0, 1e-12, rtol * np.abs(ref))
        if np.any(np.abs(got - ref) > tolerance):
            raise AssertionError((case["id"], key, got, ref))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="cpu")
    args = parser.parse_args()
    devices = ("cpu", "cuda") if args.device == "both" else (args.device,)
    cases = [
        json.loads(line)
        for line in Path(__file__)
        .with_name("lammps-20250722.jsonl")
        .read_text()
        .splitlines()
    ]
    if len(cases) != 9 or len({case["id"] for case in cases}) != 9:
        raise ValueError("Expected nine distinct cases")
    for case in cases:
        if case["version"] != 20250722 or case["units"] != "metal":
            raise ValueError(case["id"])
        if case["id"] == "cosine/squared-equilibrium":
            np.testing.assert_equal(case["energy"], 0.0)
        for driver in (Evaluate, MD):
            cpu = None
            for device in devices:
                result = evaluate(case, driver, device)
                print(
                    json.dumps(
                        {
                            "id": case["id"],
                            "driver": driver.__name__,
                            "device": device,
                            "oracle": case["version"],
                            **result,
                        }
                    ),
                    flush=True,
                )
                compare(case, result)
                if device == "cpu":
                    cpu = result
                elif cpu is not None:
                    compare({"id": case["id"], **cpu}, result, 1e-9)
                if case["id"] in ("cosine/squared-acute", "cosine/squared-chain"):
                    swap = case["id"].endswith("chain")
                    wrong = evaluate(
                        case, driver, device, scale=1 if swap else 2, swap=swap
                    )
                    try:
                        compare(case, wrong)
                    except AssertionError:
                        print(
                            json.dumps(
                                {
                                    "negative_control": "swap types"
                                    if swap
                                    else "double K",
                                    "driver": driver.__name__,
                                    "device": device,
                                }
                            )
                        )
                    else:
                        raise AssertionError(
                            "Comparison accepted incorrect coefficients"
                        )
