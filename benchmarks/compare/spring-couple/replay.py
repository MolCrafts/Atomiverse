"""Replay the LAMMPS coupled spring in LJ units through public Verlet."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.md import FixSpringCouple, MD
from atomiverse.md.integrator import VelocityVerlet

pins = Path(__file__).resolve().parents[3] / "regressions/md/spring-couple/lammps.jsonl"
for line in pins.read_text().splitlines():
    pin = json.loads(line)
    assert pin["version"] == 20250722
    if pin["step"] == 0:
        frame = molpy.Frame()
        frame.meta["units_style"] = "lj"
        frame.box = molpy.Box(
            molpy.core.Cell.matrix([[16, 2, 1], [0, 16, -1], [0, 0, 16]])
        )
        atoms = molpy.Block()
        rows = np.array([2, 0, 3, 1])
        atoms.insert("tag", (rows + 1).astype(np.int32))
        atoms.insert("mass", np.array([1.0, 2.0, 3.0, 1.0])[rows])
        atoms.insert("type_id", np.array([1, 2, 3, 1], dtype=np.uint64)[rows])
        atoms.insert("group_mask", np.array([1, 3, 2, 0], dtype=np.uint64)[rows])
        for j, axis in enumerate("xyz"):
            atoms.insert(axis, np.array(pin["x"][j::3])[rows])
            atoms.insert("v" + axis, np.zeros(4))
            atoms.insert(
                "i" + axis, np.array([0, 0, int(j == 1), 0], dtype=np.int32)[rows]
            )
        frame["atoms"] = atoms
        sim = MD(device="cpu", units="lj")
        sim.set_integrator(VelocityVerlet(0.002))
        spring = FixSpringCouple(2.5, 1, 2, (0.5, None, -1), pin["r0"])
        sim.set_evaluator(spring)
    sim.run(frame, int(pin["step"] > 0))
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[order].ravel()
    actual = np.array(
        [
            spring.last_energy,
            frame.meta["energy"],
            *spring.force,
            spring.signed_magnitude,
            *forces,
        ]
    )
    ref = np.array([pin["spring"], pin["pe"], *pin["vector"], *pin["force"]])
    np.testing.assert_allclose(actual, ref, rtol=1e-8, atol=0, equal_nan=False)
    nz = ref != 0
    print(
        json.dumps(
            dict(
                case=pin["case"],
                step=pin["step"],
                max_relative=float(np.max(abs(actual[nz] / ref[nz] - 1))),
            )
        )
    )
