"""Replay independent energy and signed-force columns through local drivers."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.angle import Table


def evaluate(case, driver_type, control=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = case["units"]
    frame.box = molpy.Box.cube(float(case["side"]))
    atoms = molpy.Block()
    for axis, values in zip(
        "xyz", np.asarray(case["positions"], dtype=float).T, strict=True
    ):
        atoms.insert(axis, values.copy())
    n = len(case["tags"])
    atoms.insert("tag", np.asarray(case["tags"], dtype=np.int32))
    atoms.insert("type_id", np.asarray(case["types"], dtype=np.uint64))
    atoms.insert("mass", np.ones(n))
    frame["atoms"] = atoms
    angles = molpy.Block()
    rows = np.arange(n - 2, dtype=np.uint64)
    for i, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, rows + i)
    angles.insert("type_id", rows)
    frame["angles"] = angles

    points, mode, sections = case["params"]
    x, energy, force = [], [], []
    for section in sections:
        knots, values, forces = zip(*section["samples"], strict=True)
        x.append(list(knots))
        energy.append(list(values))
        force.append(list(forces))
    fp = [section["fp"] for section in sections]
    if control == "interior":
        force[0][2] += 0.001
    if control == "invert":
        force = [[-q for q in row] for row in force]
    if control == "secants":
        grid = np.linspace(0, 180, points)
        for i, knots in enumerate(x):
            energy[i] = np.interp(grid, knots, energy[i]).tolist()
            force[i] = np.interp(grid, knots, force[i]).tolist()
            x[i] = grid.tolist()
    driver = driver_type(device="cpu", units=case["units"])
    driver.set_evaluator(Table(x, energy, force, points, mode, fp))
    if driver_type is MD:
        driver.set_integrator(VelocityVerlet(0.001))
        driver.enable_profiling("off")
        driver.run(frame, 0)
    else:
        driver.run(frame)
    atoms = frame["atoms"]
    tags = np.asarray(atoms["tag"])
    order = np.argsort(tags)
    np.testing.assert_array_equal(tags[order], case["tags"])
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[order]
    return np.r_[
        frame.meta["energy"],
        frame.meta["energy_angle"],
        forces.ravel(),
        frame.meta["stress"],
    ]


if __name__ == "__main__":
    for line in (
        Path(__file__).with_name("lammps-20250722.jsonl").read_text().splitlines()
    ):
        case = json.loads(line)
        expected = np.r_[
            case["energy"], case["energy"], np.ravel(case["forces"]), case["virial"]
        ]
        for driver in (Evaluate, MD):
            actual = evaluate(case, driver)
            np.testing.assert_allclose(
                actual, expected, rtol=1e-8, atol=0, equal_nan=False, err_msg=case["id"]
            )
            if case["id"] == "table-linear-knot":
                for control in ("interior", "invert", "secants"):
                    wrong = evaluate(case, driver, control)
                    if np.allclose(wrong, expected, rtol=1e-8, atol=0):
                        raise AssertionError(f"{control} escaped detection")
            nonzero = expected != 0
            print(
                json.dumps(
                    dict(
                        id=case["id"],
                        version=case["version"],
                        driver=driver.__name__,
                        values=actual.tolist(),
                        max_relative=float(
                            np.max(
                                np.abs((actual - expected)[nonzero] / expected[nonzero])
                            )
                        ),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
