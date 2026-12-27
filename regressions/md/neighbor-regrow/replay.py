"""Exercise zero-step setup and continuing MD against the LJ slab pins."""

import json
import os
from pathlib import Path
import subprocess
import sys

import atomiverse as av
import molpy
import numpy as np

pins = [
    json.loads(row)
    for row in Path(__file__)
    .with_name("lammps-20250722.jsonl")
    .read_text()
    .splitlines()
]
assert [p["step"] for p in pins] == list(range(5))
assert all(p["version"] == 20250722 for p in pins)
start = np.column_stack([np.reshape(pins[0][k], (64, 3)) for k in ("x", "v")])


def state(pin):
    return np.r_[
        pin["energy"],
        pin["virial"],
        np.column_stack([np.reshape(pin[k], (64, 3)) for k in ("x", "v", "f")]).ravel(),
    ]


def public_run(device):
    f, a = molpy.Frame(), molpy.Block()
    f.meta["units_style"] = "lj"
    f.box = molpy.Box.cube(24.0)
    a.insert("tag", np.arange(1, 65, dtype=np.int32))
    a.insert("mass", np.ones(64))
    a.insert("type_id", np.zeros(64, dtype=np.uint64))
    for k, values in zip(("x", "y", "z", "vx", "vy", "vz"), start.T, strict=True):
        a.insert(k, values.copy())
    f["atoms"] = a
    sim = av.MD(dt=0.01, units="lj", device=device)
    sim.set_neighbor(av.NeighborList(2.5, 0.3))
    sim.set_evaluator(av.PairLJCut(1.0, 1.0, 2.5))
    sim.set_thermo(1)
    if device == "cuda":
        # Demand the virial on each step, including setup.
        sim.set_pressure_series(os.devnull, 1, 1.0, 0)
    for i, pin in enumerate(pins):
        sim.run(f, int(i != 0))
        atoms = f["atoms"]
        order = np.argsort(atoms["tag"])
        data = np.column_stack(
            [atoms[key] for key in ("x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz")]
        )
        actual = np.r_[f.meta["energy"], f.meta["stress"], data[order].ravel()]
        np.testing.assert_allclose(actual, state(pin), rtol=1e-8, atol=0)
        yield actual


cpu = list(public_run("cpu"))
print("LAMMPS 20250722 CPU PASS")
if len(sys.argv) > 1:
    for actual, expected in zip(public_run("cuda"), cpu, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=0)
    cases = [(step, reserve) for step in range(1, 5) for reserve in (2, 4)]
    deck = "".join(
        f"{i} {reserve} " + " ".join(map(str, start.ravel())) + "\n"
        for i, reserve in cases
    )
    out = subprocess.run(
        [sys.argv[1]], input=deck, stdout=subprocess.PIPE, text=True, check=True
    )
    for line, (i, reserve) in zip(out.stdout.splitlines(), cases, strict=True):
        values = np.fromstring(line, sep=" ")
        assert values[0] == (4 if i >= 2 else reserve)
        rows = values[8:].reshape(64, 10)
        actual = np.r_[values[1:8], rows[np.argsort(rows[:, 0]), 1:].ravel()]
        np.testing.assert_allclose(actual, cpu[i], rtol=1e-9, atol=0)
        np.testing.assert_allclose(actual, state(pins[i]), rtol=1e-8, atol=0)
        print(f"LAMMPS 20250722 CUDA step={i} reserve={reserve} PASS")
