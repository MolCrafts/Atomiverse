"""Replay the isolated bond pins through public Python drivers."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.bond import Morse


def evaluate(case, driver_type):
    frame = molpy.Frame()
    frame.meta["units_style"] = case["units"]
    frame.box = molpy.Box.cube(float(case["side"]))
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.asarray(case["positions"], float).T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("tag", np.asarray(case["tags"], np.int32))
    atoms.insert("mass", np.ones(len(case["tags"])))
    atoms.insert("type_id", np.ones(len(case["tags"]), np.uint64))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    # Atom tags in the deck are consecutive from 1. Frame endpoints are rows.
    for key, values in zip(
        ("type_id", "atomi", "atomj"),
        np.asarray(case["bonds"], np.uint64).T,
        strict=True,
    ):
        bonds.insert(key, values - 1)
    frame["bonds"] = bonds
    driver = driver_type(device="cpu", units=case["units"])
    driver.set_evaluator(Morse(*np.asarray(case["params"]).T.tolist()))
    if driver_type is MD:
        driver.set_integrator(VelocityVerlet(0.0001))
        driver.run(frame, 0)
    else:
        driver.run(frame)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], case["tags"])
    result = {
        "energy": float(frame.meta["energy"]),
        "ebond": float(frame.meta["energy_bond"]),
        "forces": np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])[
            order
        ].tolist(),
        "virial": np.asarray(frame.meta["stress"]).tolist(),
    }
    for key, value in result.items():
        observed, expected = np.asarray(value), np.asarray(case[key])
        if observed.shape != expected.shape or not (
            np.isfinite(observed).all() and np.isfinite(expected).all()
        ):
            raise ValueError(f"{case['id']} invalid {key}")
        np.testing.assert_allclose(
            observed, expected, rtol=1e-8, atol=0, err_msg=f"{case['id']} {key}"
        )
    print(
        json.dumps(
            dict(
                id=case["id"],
                driver=driver_type.__name__,
                version=case["version"],
                **result,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    with Path(__file__).with_name("lammps-20250722.jsonl").open() as source:
        cases = list(map(json.loads, source))
    if [case["id"] for case in cases] != [
        "compressed",
        "stretched",
        "equilibrium",
        "periodic",
        "mixed",
        "overlap",
        "batch",
    ]:
        raise ValueError("Expected seven distinct LAMMPS geometries")
    for case in cases:
        for driver_type in (Evaluate, MD):
            evaluate(case, driver_type)
    mixed = next(case for case in cases if case["id"] == "mixed")
    mixed["params"][1][0] *= 2
    try:
        evaluate(mixed, Evaluate)
    except AssertionError as error:
        if "mixed energy" not in str(error):
            raise
        print(json.dumps({"control": "changed second depth rejected"}))
    else:
        raise RuntimeError("Incorrect second depth passed")
