"""Replay the zbl archive through both public drivers."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import MD, Evaluate
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import ZBL


def evaluate(case, driver):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    data = np.asarray(case["atoms"], dtype=float)
    count = len(data)
    atoms.insert("tag", np.arange(1, count + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(count))
    atoms.insert("type_id", np.zeros(count, dtype=np.uint64))
    atoms.insert("atomic_number", data[:, 0].astype(np.uint64))
    for axis, values in zip("xyz", data[:, 1:].T, strict=True):
        atoms.insert(axis, values.copy())
    frame["atoms"] = atoms

    pair = ZBL(1, 3)
    sim = driver(device="cpu", units="metal")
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
    pins = Path(__file__).resolve().parents[3] / "regressions/forcefield/zbl/pin.jsonl"
    for line in pins.read_text().splitlines():
        case = json.loads(line)
        ref = np.asarray(case["values"]) * (14.399645478487878 / 14.399645)
        bounds = 1e-8 * abs(ref)
        if case["case"] in ("r=3", "r=3.05", "r=3.1"):
            np.testing.assert_array_equal(ref, 0)
            bounds.fill(0)
        for driver in (MD, Evaluate):
            result = evaluate(case, driver)
            error = abs(result - ref)
            print(
                json.dumps(
                    {
                        "case": case["case"],
                        "driver": driver.__name__,
                        "lammps": case["version"],
                        "values": result.tolist(),
                        "max_relative": max(
                            error[ref != 0] / abs(ref[ref != 0]), default=0
                        ),
                    },
                    allow_nan=False,
                ),
                flush=True,
            )
            np.testing.assert_array_less(error, np.nextafter(bounds, np.inf))
