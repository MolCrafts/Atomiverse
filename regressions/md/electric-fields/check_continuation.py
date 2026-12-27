"""Replay editable cosine schedules through local MD against LAMMPS 20250722."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np

from atomiverse import NeighborList
from atomiverse.md import MD, FixOscillatingEfield


def replay(pin, device):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.from_lengths_tilts([16, 18, 20], [0, 0, 0])
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    atoms.insert("type_id", np.ones(3, dtype=np.uint32))
    atoms.insert("charge", np.array([1.0, -0.5, 0.0]))
    atoms.insert("mass", np.full(3, 40.0))
    for axis, x, v, image in (
        ("x", [15.99, 0.01, 8], [20, -20, 0], [2, -1, 0]),
        ("y", [4, 12, 9], [1, 2, 0], [-2, 1, 0]),
        ("z", [5, 15, 10], [-2, 1, 0], [1, -2, 0]),
    ):
        atoms.insert(axis, np.array(x, float))
        atoms.insert("v" + axis, np.array(v, float))
        atoms.insert("i" + axis, np.array(image, np.int32))
    frame["atoms"] = atoms
    field = FixOscillatingEfield(0.1, -0.05, 0.2, 0.008, 0.001, 0.37, device=device)
    sim = MD(dt=0.001, units="metal", device=device)
    sim.set_neighbor(NeighborList(3.0, 0.01))
    sim.set_evaluator(field)
    if pin["observation"] == "continuous":
        sim.run(frame, 4)
    else:
        sim.run(frame, 3)
        s = pin["schedule"]
        field.Ex0, field.Ey0, field.Ez0 = s["x"], s["y"], s["z"]
        field.period, field.phase = s["period"], s["phase"]
        if pin["observation"] == "split":
            sim.run(frame, 0)
        sim.run(frame, pin["step"] - 3)

    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], [1, 2, 3])
    result = dict(
        field=frame.meta["energy"],
        pe=frame.meta["energy"],
        virial=list(frame.meta["stress"]),
    )
    for key, prefix in (
        ("position", ""),
        ("velocity", "v"),
        ("force", "f"),
        ("image", "i"),
    ):
        rows = np.column_stack([atoms[prefix + axis] for axis in "xyz"])
        result[key] = rows[order].ravel().tolist()
    return result


def compare(result, reference, tolerance):
    np.testing.assert_array_equal(result["image"], reference["image"])
    for key, count in (
        ("pe", 1),
        ("field", 1),
        ("virial", 6),
        ("position", 9),
        ("velocity", 9),
        ("force", 9),
    ):
        actual = np.atleast_1d(result[key])
        expected = np.atleast_1d(reference[key])
        assert actual.shape == expected.shape == (count,), key
        assert np.isfinite([actual, expected]).all(), key
        limit = np.where(expected == 0, 1e-12, tolerance * np.abs(expected))
        assert np.all(np.abs(actual - expected) <= limit), (key, actual, expected)


if __name__ == "__main__":
    pins = Path(__file__).with_name("continuation-lammps.jsonl")
    for line in pins.read_text().splitlines():
        pin = json.loads(line)
        assert pin["version"] == 20250722
        # Python copies the registered integrator. C++ covers live dt edits.
        if pin["schedule"]["dt"] != 0.001:
            continue
        cpu = replay(pin, "cpu")
        compare(cpu, pin, 1e-8)
        results = {"cpu": cpu}
        if sys.argv[1:] == ["cuda"]:
            results["cuda"] = replay(pin, "cuda")
            compare(results["cuda"], pin, 1e-8)
            compare(results["cuda"], cpu, 1e-9)
        print(
            json.dumps(
                dict(
                    case=pin["case"],
                    observation=pin["observation"],
                    version=pin["version"],
                    **results,
                )
            ),
            flush=True,
        )
