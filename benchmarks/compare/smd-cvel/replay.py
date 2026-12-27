"""Replay LAMMPS cvel observations through public Verlet MD in LJ units."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.md import MD, FixSmdCvel
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList

PINS = Path(__file__).resolve().parents[3] / "regressions/md/smd-cvel/lammps.jsonl"


def trajectory(pin):
    selected = pin["group"] == "selected"
    sim = MD(device="cpu", units="lj")
    sim.set_integrator(VelocityVerlet(0.01))
    sim.set_neighbor(NeighborList(3, 0.01))
    pull = FixSmdCvel(
        2.5,
        pin["speed"],
        (1, None if selected else 3, 2),
        0.75,
        1 if selected else None,
    )
    sim.set_evaluator(pull)
    return sim, pull


def replay():
    for line in PINS.read_text().splitlines():
        pin = json.loads(line)
        assert pin["version"] == 20250722
        step = pin["step"]
        if step == 0:
            frame = molpy.Frame()
            frame.meta["units_style"] = "lj"
            frame.box = molpy.Box(
                molpy.core.Cell.matrix([[16, 2, 1], [0, 16, -1], [0, 0, 16]])
            )
            atoms = molpy.Block()
            atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
            atoms.insert("type_id", np.array([1, 2, 1], dtype=np.uint64))
            atoms.insert("mass", np.array([1.0, 3.0, 1.0]))
            for d, axis in enumerate("xyz"):
                atoms.insert(axis, np.array(pin["x"][d::3]))
                atoms.insert("v" + axis, np.array(pin["v"][d::3]))
                atoms.insert("i" + axis, np.array(pin["image"][d::3], dtype=np.int32))
            frame["atoms"] = atoms
            sim, pull = trajectory(pin)
            previous = 0
            start = frame.copy()
        sim.run(frame, step - previous)
        previous = step
        actual = [
            *pull.force,
            pull.projected_force,
            pull.next_target,
            pull.distance,
            pull.accumulated_work,
            *pull.com,
            pull.current_target,
            pull.last_energy,
            frame.meta["energy"],
            *frame.meta["stress"],
        ]
        expected = [
            *pin["vector"],
            *pin["com"],
            pin["vector"][4] - pin["speed"] * 0.01,
            pin["energy"],
            pin["check"],
            *(np.array(pin["pressure"]) * 16**3),
        ]
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(atoms["tag"][order], [1, 2, 3])
        for prefix, key in (("f", "f"), ("", "x"), ("v", "v"), ("i", "image")):
            values = np.column_stack([atoms[prefix + d] for d in "xyz"])[order].ravel()
            if key == "image":
                np.testing.assert_array_equal(values, pin[key])
            else:
                actual.extend(values)
                expected.extend(pin[key])
        np.testing.assert_allclose(
            actual, expected, rtol=1e-8, atol=0, equal_nan=False, verbose=True
        )
        if step == 2:
            other, reset = trajectory(pin)
            other.run(frame.copy(), 0)
            assert not np.isclose(
                reset.next_target, pull.next_target, rtol=1e-8, atol=0
            )
        if step == 6:
            whole, continuous = trajectory(pin)
            whole.run(start, 6)
            np.testing.assert_allclose(
                continuous.accumulated_work, pull.accumulated_work, rtol=1e-8, atol=0
            )
        ref = np.array(expected)
        print(
            json.dumps(
                dict(
                    version=pin["version"],
                    group=pin["group"],
                    step=step,
                    max_relative=float(
                        np.max(
                            np.abs(
                                (np.array(actual) - ref) / np.where(ref == 0, 1, ref)
                            )
                        )
                    ),
                )
            )
        )


if __name__ == "__main__":
    replay()
