"""Replay Fourier angle pins through local drivers and perturb C2 and C0 separately."""

import argparse
import json
import os
from pathlib import Path

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.angle import Fourier


def evaluate(case, driver_type, device="cpu"):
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
    for key, column in zip(
        ("atomi", "atomj", "atomk", "type_id"),
        np.asarray(case["angles"], dtype=np.uint64).T,
        strict=True,
    ):
        angles.insert(key, column.copy())
    frame["angles"] = angles
    driver = driver_type(device=device, units=case["units"])
    driver.set_evaluator(Fourier(*np.atleast_2d(case["params"]).T.tolist()))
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    device = parser.parse_args().device
    for line in (
        Path(__file__).with_name("lammps-20250722.jsonl").read_text().splitlines()
    ):
        case = json.loads(line)
        expected = np.r_[
            case["energy"], case["energy"], np.ravel(case["forces"]), case["virial"]
        ]
        for driver in (Evaluate, MD):
            actual = evaluate(case, driver, device)
            if device == "cuda":
                np.testing.assert_allclose(
                    actual, evaluate(case, driver), rtol=1e-9, atol=0, equal_nan=False
                )
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1e-8,
                atol=0,
                equal_nan=False,
                err_msg=f"{case['id']} {driver.__name__}",
            )
            print(
                json.dumps(
                    dict(
                        id=case["id"],
                        driver=driver.__name__,
                        version=case["version"],
                        values=actual.tolist(),
                    ),
                    allow_nan=False,
                )
            )
            if case["id"] == "fourier-acute":
                k, c0, c1, c2 = case["params"]
                control = evaluate(dict(case, params=[k, c0, c1, 0]), driver, device)
                for label, part in (
                    ("energy", slice(0, 2)),
                    ("force", slice(2, -6)),
                    ("virial", slice(-6, None)),
                ):
                    if np.allclose(control[part], expected[part], rtol=1e-8, atol=0):
                        raise AssertionError(f"Missing C2 escaped the {label} check")
                shifted = evaluate(
                    dict(case, params=[k, c0 + 1, c1, c2]), driver, device
                )
                np.testing.assert_allclose(
                    shifted[:2], expected[:2] + k, rtol=1e-8, atol=0
                )
                np.testing.assert_array_equal(shifted[2:], actual[2:])
                print(
                    json.dumps(
                        dict(
                            id=case["id"],
                            driver=driver.__name__,
                            without_c2=control.tolist(),
                            shifted_energy=shifted[0],
                        ),
                        allow_nan=False,
                    )
                )
