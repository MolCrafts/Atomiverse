"""Replay the isolated dihedral pins through public Python drivers."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.dihedral import Table

table = (
    Path(__file__).resolve().parents[3]
    / "tools/lammps_oracle/inputs/dihedral-table/torsions.table"
)
DATA = {}
blocks = table.read_text().strip().split("\n\n")
for header_block, samples in zip(blocks[::2], blocks[1::2], strict=True):
    name, header = header_block.splitlines()
    values = np.loadtxt(samples.splitlines(), ndmin=2)
    assert len(values) == int(header.split()[1])
    angles, energies = values[:, 1:3].T
    torques = values[:, 3] if values.shape[1] == 4 else np.array([])
    if "DEGREES" in header:
        angles, torques = np.deg2rad(angles), np.rad2deg(torques)
    DATA[name] = angles.tolist(), energies.tolist(), torques.tolist()


def evaluate(case, driver_type):
    params = case["params"]
    rows = [DATA[k] for k in params["sections"]]
    potential = Table(
        *zip(*rows, strict=True),
        params["points"],
        spline=params.get("style") == "spline",
    )
    if "rejection" in case:
        raise AssertionError(case["id"])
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
    dihedrals = molpy.Block()
    # Atom tags in the deck are consecutive from 1. Frame endpoints are rows.
    for key, values in zip(
        ("type_id", "atomi", "atomj", "atomk", "atoml"),
        np.asarray(params["tuples"], np.uint64).T,
        strict=True,
    ):
        dihedrals.insert(key, values - 1)
    frame["dihedrals"] = dihedrals
    driver = driver_type(device="cpu", units=case["units"])
    driver.set_evaluator(potential)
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
        "edihed": float(frame.meta["energy_dihedral"]),
        "forces": np.column_stack([atoms[k] for k in ("fx", "fy", "fz")])[
            order
        ].tolist(),
        "virial": np.asarray(frame.meta["stress"]).tolist(),
    }
    maximum = 0.0
    for key, value in result.items():
        observed, expected = np.asarray(value), np.asarray(case[key])
        if observed.shape != expected.shape or not (
            np.isfinite(observed).all() and np.isfinite(expected).all()
        ):
            raise ValueError(f"{case['id']} invalid {key}")
        nonzero = expected != 0
        np.testing.assert_array_equal(observed[~nonzero], 0)
        maximum = max(
            maximum,
            float(
                np.max(
                    np.abs((observed[nonzero] - expected[nonzero]) / expected[nonzero]),
                    initial=0,
                )
            ),
        )
        np.testing.assert_allclose(
            observed, expected, rtol=1e-8, atol=0, err_msg=f"{case['id']} {key}"
        )
    print(
        json.dumps(
            dict(
                id=case["id"],
                driver=driver_type.__name__,
                version=case["version"],
                max_relative=maximum,
                **result,
            ),
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    with Path(__file__).with_name("lammps-20250722.jsonl").open() as source:
        cases = list(map(json.loads, source))
    assert len({c["id"] for c in cases}) == 26
    for case in cases:
        if "rejection" in case:
            with np.testing.assert_raises(ValueError):
                evaluate(case, Evaluate)
            continue
        for driver_type in (Evaluate, MD):
            evaluate(case, driver_type)
