"""Replay LAMMPS pins with different raw angle IDs and atom row orders."""

import argparse
import json
import os
from pathlib import Path

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.angle import Harmonic


def evaluate(case, driver_type, ids, order, *, device="cpu", convert=True):
    frame = molpy.Frame()
    frame.meta["units_style"] = case["units"]
    frame.box = molpy.Box.cube(float(case["side"]))
    atoms = molpy.Block()
    tags = np.asarray(case["tags"], dtype=np.int32)[order]
    atoms.insert("tag", tags)
    atoms.insert("mass", np.ones(len(tags)))
    atoms.insert("type_id", np.ones(len(tags), dtype=np.uint64))
    for axis, values in zip(
        "xyz", np.asarray(case["positions"], dtype=float)[order].T, strict=True
    ):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms

    rows = {tag: i for i, tag in enumerate(tags)}
    angles = molpy.Block()
    for axis, endpoints in zip("ijk", zip(*case["angles"], strict=True), strict=True):
        angles.insert(
            "atom" + axis, np.array([rows[t] for t in endpoints], dtype=np.uint64)
        )
    angles.insert("type_id", np.array(ids, dtype=np.uint64))
    frame["angles"] = angles
    table = np.zeros((max(ids) + 1, 2))
    table[ids] = case["params"]
    k, theta = table.T
    driver = driver_type(device=device, units=case["units"])
    driver.set_evaluator(
        Harmonic(k.tolist(), (np.radians(theta) if convert else theta).tolist())
    )
    if driver_type is MD:
        driver.set_integrator(VelocityVerlet(0.001))
        driver.enable_profiling("off")
        if device == "cuda":
            driver.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)
        driver.run(frame, 0)
    else:
        driver.run(frame)
    atoms = frame["atoms"]
    tags = np.asarray(atoms["tag"])
    np.testing.assert_array_equal(np.sort(tags), case["tags"])
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[np.argsort(tags)]
    result = np.r_[
        frame.meta["energy"],
        frame.meta["energy_angle"],
        forces.ravel(),
        frame.meta["stress"],
    ]
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite result for {case['id']}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cuda", action="store_true", help="also check CUDA against CPU and LAMMPS"
    )
    args = parser.parse_args()
    for line in (
        Path(__file__).with_name("lammps-20250722.jsonl").read_text().splitlines()
    ):
        case = json.loads(line)
        expected = np.r_[
            case["energy"], case["energy"], np.ravel(case["forces"]), case["virial"]
        ]
        rows = np.arange(len(case["tags"]))
        count = len(case["angles"])
        for driver in (Evaluate, MD):
            control = evaluate(case, driver, case["angle_types"], rows, convert=False)
            if np.isclose(control[0], expected[0], rtol=1e-8, atol=0):
                raise AssertionError("Unconverted degrees escaped detection")
            if args.cuda:
                bad = evaluate(
                    case,
                    driver,
                    case["angle_types"],
                    rows,
                    device="cuda",
                    convert=False,
                )
                if np.isclose(bad[0], expected[0], rtol=1e-8, atol=0):
                    raise AssertionError("CUDA accepted unconverted degrees undetected")
            for ids in (list(range(count)), list(range(1, count + 1)), [2, 5][:count]):
                for order in (rows, np.roll(rows, 1)):
                    actual = evaluate(case, driver, ids, order)
                    np.testing.assert_allclose(
                        actual,
                        expected,
                        rtol=1e-8,
                        atol=0,
                        equal_nan=False,
                        err_msg=f"{case['id']} {driver.__name__} {ids} {order}",
                    )
                    extra = {}
                    if args.cuda:
                        gpu = evaluate(case, driver, ids, order, device="cuda")
                        for reference, tolerance in ((actual, 1e-9), (expected, 1e-8)):
                            np.testing.assert_allclose(
                                gpu,
                                reference,
                                rtol=tolerance,
                                atol=0,
                                err_msg=f"{case['id']} CUDA {driver.__name__} {ids} {order}",
                            )
                        extra = dict(
                            cuda_values=gpu.tolist(), cuda_degrees_energy=bad[0]
                        )
                    nonzero = expected != 0
                    error = np.abs((actual - expected)[nonzero] / expected[nonzero])
                    print(
                        json.dumps(
                            dict(
                                id=case["id"],
                                version=case["version"],
                                driver=driver.__name__,
                                ids=ids,
                                order=order.tolist(),
                                values=actual.tolist(),
                                max_relative=error.max(),
                                degrees_energy=control[0],
                                **extra,
                            ),
                            allow_nan=False,
                        ),
                        flush=True,
                    )
