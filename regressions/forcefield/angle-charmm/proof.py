"""Replay CHARMM angle pins through both local drivers and omit Kub as a control."""

import argparse
import json
import os
from pathlib import Path

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.angle import Charmm


def evaluate(case, driver_type, device, omit_ub=False):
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

    k, degrees, kub, r0 = np.atleast_2d(case["params"]).T
    driver = driver_type(device=device, units=case["units"])
    driver.set_evaluator(
        Charmm(
            k.tolist(),
            np.radians(degrees).tolist(),
            (kub * 0 if omit_ub else kub).tolist(),
            r0.tolist(),
        )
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
    parser.add_argument(
        "--cuda", action="store_true", help="also compare CUDA to CPU and LAMMPS"
    )
    devices = ("cpu", "cuda") if parser.parse_args().cuda else ("cpu",)
    for line in (
        Path(__file__).with_name("lammps-20250722.jsonl").read_text().splitlines()
    ):
        case = json.loads(line)
        expected = np.r_[
            case["energy"], case["energy"], np.ravel(case["forces"]), case["virial"]
        ]
        for driver in (Evaluate, MD):
            references = [(expected, 1e-8)]
            for device in devices:
                actual = evaluate(case, driver, device)
                record = dict(
                    id=case["id"],
                    device=device,
                    driver=driver.__name__,
                    version=case["version"],
                    values=actual.tolist(),
                )
                if case["id"] in ("charmm-acute", "charmm-ub"):
                    control = evaluate(case, driver, device, omit_ub=True)
                    record["omitted_ub_energy"] = control[0]
                    if np.isclose(control[0], expected[0], rtol=1e-8, atol=0):
                        raise AssertionError(
                            "Missing Urey–Bradley spring escaped detection"
                        )
                print(json.dumps(record, allow_nan=False), flush=True)
                for reference, tolerance in references:
                    np.testing.assert_allclose(
                        actual,
                        reference,
                        rtol=tolerance,
                        atol=0,
                        equal_nan=False,
                        err_msg=f"{case['id']} {device} {driver.__name__}",
                    )
                if device == "cpu":
                    references.append((actual, 1e-9))
