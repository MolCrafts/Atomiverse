"""Replay the SDK 9-6 archive through both public drivers."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import Evaluate, MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import SDK


def evaluate(case, driver):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    data = np.asarray(case["atoms"], dtype=float)
    count = len(data)
    atoms.insert("tag", np.arange(1, count + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(count))
    atoms.insert("type_id", data[:, 0].astype(np.uint64))
    atoms.insert("atomic_number", np.full(count, 6, dtype=np.uint64))
    for axis, values in zip("xyz", data[:, 1:].T, strict=True):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms

    if case["special"] != [1, 1, 1]:
        bonds = molpy.Block()
        starts = np.arange(count - 1, dtype=np.uint64)
        bonds.insert("atomi", starts)
        bonds.insert("atomj", starts + 1)
        bonds.insert("type_id", np.zeros(count - 1, dtype=np.uint64))
        frame["bonds"] = bonds
    rows = case["coeffs"]
    if isinstance(rows[0], list):
        params = {(i, j): values for i, j, *values in rows}
        pair = SDK(params, case["cutoff"], case["shift"], case["special"])
    else:
        pair = SDK(*rows, case["cutoff"], shift=case["shift"])
    sim = driver(device="cpu", units="lj")
    sim.set_evaluator(pair)
    sim.set_neighbor(NeighborList(pair.cutoff, 0.3))
    if driver is MD:
        sim.enable_profiling("off")
        sim.set_integrator(VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], np.arange(1, count + 1))
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    return np.array(
        [frame.meta["energy"], *forces[order].ravel(), *frame.meta["stress"]]
    )


if __name__ == "__main__":
    pins = (
        Path(__file__).resolve().parents[3]
        / "regressions/forcefield/sdk-pair/lammps.jsonl"
    )
    for line in pins.read_text().splitlines():
        case = json.loads(line)
        ref = np.asarray(case["values"])
        bounds = np.where(ref == 0, 1e-12, 1e-8 * abs(ref))
        physical_zero = ref == 0
        if case["case"] == "minimum":
            physical_zero[1:] = True
            bounds[1:] = 1e-12
        if case["case"] in ("cut", "outside", "excluded"):
            np.testing.assert_array_equal(ref, 0)
            bounds.fill(0)
        for driver in (MD, Evaluate):
            result = evaluate(case, driver)
            error = abs(result - ref)
            print(
                json.dumps(
                    dict(
                        case=case["case"],
                        driver=driver.__name__,
                        lammps=case["version"],
                        values=result.tolist(),
                        max_relative=max(
                            error[~physical_zero] / abs(ref[~physical_zero]), default=0
                        ),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
            np.testing.assert_array_less(error, np.nextafter(bounds, np.inf))
