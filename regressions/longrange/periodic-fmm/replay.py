"""Compare the public drivers with both LAMMPS splits, by tag."""

import json
from pathlib import Path

import atomiverse as av
import molpy
import numpy as np


def run(case, md, scale, order=32, shells=4, capacity=96):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.from_lengths_tilts(case["lengths"], [0, 0, 0])
    atoms = molpy.Block()
    n = len(case["sites"])
    atoms.insert("tag", np.arange(n, 0, -1, dtype=np.int32))
    atoms.insert("mass", np.ones(n))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint64))
    atoms.insert("charge", np.array(case["charges"][::-1], dtype=float))
    for axis, values in zip("xyz", np.array(case["sites"][::-1], dtype=float).T):
        atoms.insert(axis, values.copy())
        atoms.insert("v" + axis, np.zeros(n))
        atoms.insert("i" + axis, np.zeros(n, dtype=np.int32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for name, value in (("atomi", n - 1), ("atomj", n - 2), ("type_id", 1)):
        bonds.insert(name, np.array([value], dtype=np.uint64))
    frame["bonds"] = bonds
    driver = (av.MD if md else av.Evaluate)(units="lj")
    driver.set_evaluator(av.PeriodicFMM(order, shells, [scale, 1, 1], capacity))
    if md:
        driver.set_integrator(av.VelocityVerlet(0.001))
        driver.set_thermo(1)
        driver.run(frame, 0)
    else:
        driver.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + a] for a in "xyz"])[np.argsort(atoms["tag"])]
    return np.r_[frame.meta["energy"], forces.ravel(), frame.meta["stress"]]


if __name__ == "__main__":
    pins = Path(__file__).with_name("lammps-20250722.jsonl")
    for case in map(json.loads, pins.read_text().splitlines()):
        ref = np.r_[case["energy"], case["forces"], case["virial"]]
        for md in (False, True):
            values = run(case, md, case["scale"], capacity=1 if md else 96)
            error = np.abs(values / ref - 1)
            print(json.dumps(dict(md=md, scale=case["scale"], error=error.max(), values=values.tolist())))
            np.testing.assert_allclose(values, ref, rtol=1e-8, atol=0)
        if case["scale"] == 0:
            assert not np.allclose(run(case, False, 1), ref, rtol=1e-8, atol=0)
