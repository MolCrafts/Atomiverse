"""Replay LAMMPS 20250722 snapshots through local Python MD."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import NeighborList
from atomiverse.md import MD, FixGravity

pins = Path(__file__).with_name("lammps-20250722.jsonl")
for line in pins.read_text().splitlines():
    row = json.loads(line)
    assert row["version"] == 20250722
    if row["step"] == 0:
        frame = molpy.Frame()
        frame.box = molpy.Box.cube(10.0)
        frame.meta["units_style"] = row["units"]
        atoms = molpy.Block()
        atoms.insert("tag", np.array(row["tags"], dtype=np.int32))
        atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
        atoms.insert("mass", np.array(row["mass"]))
        for i, axis in enumerate("xyz"):
            atoms.insert(axis, np.array(row["x"][i::3]))
            atoms.insert("v" + axis, np.array(row["v"][i::3]))
            atoms.insert("i" + axis, np.array(row["image"][i::3], dtype=np.int32))
        frame["atoms"] = atoms
        sim = MD(device="cpu", units=row["units"], dt=0.05)
        sim.set_neighbor(NeighborList(2.5, 0.01))
        field = FixGravity(row["g"], *row["direction"])
        sim.set_evaluator(field)
        if row["case"] == "additive":
            sim.set_evaluator(FixGravity(0.125, 0, 0, 1))
    sim.run(frame, row["steps"])
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], row["tags"])
    for key, prefix in (("force", "f"), ("x", ""), ("v", "v"), ("image", "i")):
        actual = np.column_stack([atoms[prefix + a] for a in "xyz"])[order].ravel()
        np.testing.assert_allclose(actual, row[key], rtol=1e-8, atol=0)
    np.testing.assert_allclose(field.last_energy, row["gravity"], rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["energy"], row["pe"], rtol=1e-8, atol=0)
    print(
        row["version"],
        row["case"],
        row["step"],
        field.last_energy,
        frame.meta["energy"],
    )
