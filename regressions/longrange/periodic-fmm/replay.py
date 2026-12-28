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
    sites = case["sites"] if md else np.reshape(case["final_sites"], (-1, 3))
    for axis, values in zip("xyz", np.array(sites[::-1], dtype=float).T):
        atoms.insert(axis, values.copy())
        velocity = np.zeros(n)
        if case["steps"] and axis == "x":
            velocity[-1] = 1.5
        atoms.insert("v" + axis, velocity)
        atoms.insert("i" + axis, np.zeros(n, dtype=np.int32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    for name, value in (("atomi", n - 1), ("atomj", n - 2), ("type_id", 1)):
        bonds.insert(name, np.array([value], dtype=np.uint64))
    frame["bonds"] = bonds
    driver = (av.MD if md else av.Evaluate)(units="lj")
    driver.set_evaluator(av.PeriodicFMM(order, shells, [scale, 1, 1], capacity))
    if md:
        driver.set_integrator(av.VelocityVerlet(0.01))
        driver.set_thermo(1)
        driver.run(frame, case["steps"])
    else:
        driver.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + a] for a in "xyz"])[np.argsort(atoms["tag"])]
    xyz = np.column_stack([atoms[a] for a in "xyz"])[np.argsort(atoms["tag"])]
    delta = (xyz - np.reshape(case["final_sites"], (-1, 3))) / case["lengths"]
    np.testing.assert_allclose(delta, np.rint(delta), rtol=0, atol=1e-12)
    return np.r_[frame.meta["energy"], forces.ravel(), frame.meta["stress"]]


if __name__ == "__main__":
    pins = Path(__file__).with_name("lammps-20250722.jsonl")
    references = {}
    for case in map(json.loads, pins.read_text().splitlines()):
        ref = np.r_[case["energy"], case["forces"], case["virial"]]
        key = (case["sites"][0][0], case["scale"], case["steps"])
        np.testing.assert_allclose(
            ref, references.setdefault(key, ref), rtol=1e-8, atol=0
        )
        for md in (False, True):
            values = run(case, md, case["scale"], capacity=1 if md else 96)
            error = np.abs(values / ref - 1)
            print(
                json.dumps(
                    dict(
                        md=md,
                        scale=case["scale"],
                        error=error.max(),
                        values=values.tolist(),
                    )
                )
            )
            np.testing.assert_allclose(values, ref, rtol=1e-8, atol=0)
        if case["scale"] == 0:
            assert not np.allclose(run(case, False, 1), ref, rtol=1e-8, atol=0)
    for order, shells in ((30, 4), (32, 5)):
        values = run(case, False, case["scale"], order, shells, 1)
        np.testing.assert_allclose(values, ref, rtol=1e-8, atol=0)

    # Neutral probes force a finer grid without changing charged observables.
    probes = [[i + 1.1, 6, 7] for i in range(5)]
    extended = dict(
        case, sites=case["sites"] + probes, charges=case["charges"] + [0] * 5
    )
    extended["final_sites"] = case["final_sites"] + np.ravel(probes).tolist()
    values = run(extended, False, case["scale"], capacity=1)
    np.testing.assert_allclose(np.r_[values[:13], values[-6:]], ref, rtol=1e-8, atol=0)
    np.testing.assert_array_equal(values[13:-6], 0)
