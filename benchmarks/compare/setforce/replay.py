"""Compare public Verlet startup and continuation with ID-ordered LAMMPS pins."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.md import MD, FixSetForce
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

PINS = Path(__file__).resolve().parents[3] / "regressions/md/setforce/lammps.jsonl"


def trajectory(records, split):
    start = records[0]
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12)
    atoms = molpy.Block()
    types = np.array(start["types"], dtype=np.uint64)
    atoms.insert("tag", np.array(start["tags"], dtype=np.int32))
    atoms.insert("type_id", types)
    atoms.insert("mass", np.array(start["masses"])[types - 1])
    for d, axis in enumerate("xyz"):
        atoms.insert(axis, np.array(start["x"][d::3]))
        atoms.insert("v" + axis, np.array(start["v"][d::3]))
    frame["atoms"] = atoms
    sim = MD(device="cpu", units="lj")
    sim.set_integrator(VelocityVerlet(start["dt"]))
    sim.set_neighbor(NeighborList(2.5, 0.3))
    sim.set_evaluator(LJCut(1, 1, 2.5, energy_shift=False))

    force = start["force"]
    if force:
        fix = FixSetForce(*force, type_id=start["type_id"])
        sim.set_evaluator(fix)
    selected = np.array(start["types"]) == start["type_id"]
    previous = 0
    for pin in records if split else records[-1:]:
        step = pin["step"]
        sim.run(frame, step - previous)
        previous = step
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(atoms["tag"][order], pin["tags"])
        values = {"pe": frame.meta["energy"], "virial": list(frame.meta["stress"])}
        for key, prefix in (("x", ""), ("v", "v"), ("f", "f")):
            xyz = np.column_stack([atoms[prefix + d] for d in "xyz"])
            values[key] = xyz[order].ravel().tolist()

        if force:
            values["original_force"] = list(fix.original_force)
            if force == [0, 0, 0]:
                drift = np.asarray(start["x"]) + step * start["dt"] * np.asarray(
                    start["v"]
                )
                np.testing.assert_allclose(
                    np.reshape(values["x"], (-1, 3))[selected],
                    drift.reshape(-1, 3)[selected],
                    atol=0,
                    rtol=1e-8,
                )
        errors = {}
        for key, value in values.items():
            ref = np.asarray(pin[key])
            np.testing.assert_allclose(
                value,
                ref,
                rtol=1e-8,
                atol=0,
                equal_nan=False,
                err_msg=f"{force}/{step}/{key}",
            )
            errors[key] = float(
                np.max(np.abs(value - ref) / np.where(ref == 0, 1, np.abs(ref)))
            )

        print(
            json.dumps(
                dict(
                    force=force,
                    type_id=start["type_id"],
                    step=step,
                    split=split,
                    version=pin["version"],
                    errors=errors,
                    **values,
                ),
                allow_nan=False,
            )
        )
        if step == 0:
            initial = np.reshape(values["f"], (-1, 3))
    if split:
        return initial


if __name__ == "__main__":
    pins = list(map(json.loads, PINS.read_text().splitlines()))
    if len(pins) != 21 or any(p["version"] != 20250722 for p in pins):
        raise ValueError("Expected 21 LAMMPS 20250722 checkpoints")
    for idx in range(0, len(pins), 3):
        records = pins[idx : idx + 3]
        start = records[0]
        initial = trajectory(records, True)
        trajectory(records, False)
        if idx == 0:
            control = initial
            continue
        expected = control.copy()
        for d, value in enumerate(start["force"]):
            if value is not None:
                expected[np.array(start["types"]) == start["type_id"], d] = value
        np.testing.assert_array_equal(initial, expected)
