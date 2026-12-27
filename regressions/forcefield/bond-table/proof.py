"""Replay the isolated bond pins through public Python drivers."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.bond import Table

DATA = {
    "UNIFORM": ([1, 1.5, 2, 2.5, 3], [3, 1, 0.25, 1.5, 5], [4, 2, -1, -3, -6]),
    "IRREGULAR": ([1, 1.4, 1.8, 3], [4, 2, 0.5, 6], [6, 3, -0.2, -8]),
}
DATA["INFERRED"] = DATA["IRREGULAR"]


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
    rows = [DATA[k] for k in case["sections"]]
    x, e, f = ([list(col) for col in cols] for cols in zip(*rows, strict=True))
    fp = [[-3, -9] if k == "IRREGULAR" else None for k in case["sections"]]
    if "wrong-force" in sys.argv:
        f[0][1] += 1
    if "direct" in sys.argv:
        for i in range(len(rows)):
            grid = np.linspace(x[i][0], x[i][-1], case["points"])
            e[i] = np.interp(grid, x[i], e[i]).tolist()
            f[i] = np.interp(grid, x[i], f[i]).tolist()
            x[i] = grid.tolist()
    driver.set_evaluator(Table(x, e, f, case["points"], fp))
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
    if len({c["id"] for c in cases}) != 14:
        raise ValueError("Incomplete table pins")
    for case in cases:
        if case.get("error") == "input":
            continue  # LAMMPS text syntax has no public array equivalent.
        for driver_type in (Evaluate, MD):
            try:
                evaluate(case, driver_type)
            except RuntimeError as exc:
                if case.get("error") != "range" or "lookup range" not in str(exc):
                    raise
            else:
                if "error" in case:
                    raise AssertionError(case["id"])
