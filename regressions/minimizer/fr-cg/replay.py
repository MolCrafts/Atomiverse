"""Replay the archived OpenMM quadratic through the public CPU optimizer."""

import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse.minimizer import CG, Minimize
from atomiverse.potentials.bond import Harmonic

here = Path(__file__).resolve().parent
deck = json.loads(
    (here.parents[2] / "tools/openmm_oracle/inputs/fr_cg.json").read_text()
)
pins = iter(map(json.loads, (here / "openmm.jsonl").read_text().splitlines()))
alpha = {"anisotropic": 0.25, "isotropic": 1, "stationary": 1, "restart": 3}
for case in deck["cases"]:
    name = case["name"]
    center = np.array(deck["center_A"])
    positions = np.array(case["positions_A"], dtype=float)
    offsets = np.diag(4 + positions[0] - center)
    initial = 20 + np.vstack((-offsets, offsets))
    opt = Minimize(device="cpu", units="metal")
    opt.set_optimizer(CG(alpha[name], fixed_fletcher_reeves=True))
    opt.set_evaluator(
        Harmonic((np.array(case["spring_eV_A2"]) / 4).tolist(), [8.0] * 3)
    )
    previous = positions[0] - center
    for budget, expected in enumerate(positions):
        frame = molpy.Frame()
        frame.meta["units_style"] = "metal"
        frame.box = molpy.Box.cube(40)
        atoms = molpy.Block()
        for axis, column in zip("xyz", initial.T, strict=True):
            atoms.insert(axis, column.copy())
        atoms.insert("mass", np.ones(6))
        atoms.insert("atomic_number", np.ones(6, dtype=np.uint32))
        frame["atoms"] = atoms
        bonds = molpy.Block()
        for key, start in (("atomi", 0), ("atomj", 3), ("type_id", 0)):
            bonds.insert(key, np.arange(start, start + 3, dtype=np.uint32))
        frame["bonds"] = bonds
        result = opt.run(frame, budget)
        pin = next(pins)
        assert (name, result.iterations) == (pin["case"], pin["step"]) == (name, budget)
        xyz = np.column_stack([frame["atoms"][axis] for axis in "xyz"])
        forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
        u = np.diag(xyz[3:] - xyz[:3]) / 2 - 4
        np.testing.assert_array_equal(u, expected - center)
        np.testing.assert_array_equal(center + u, pin["position_A"])
        if budget:
            direction = (u - previous) / alpha[name]
            target = (expected - positions[budget - 1]) / alpha[name]
            np.testing.assert_allclose(direction, target, rtol=1e-11, atol=0)
        previous = u
        energy = frame.meta["energy"] / 2
        force = np.diag(forces[3:])
        np.testing.assert_allclose(energy, pin["energy_eV"], rtol=1e-9, atol=0)
        np.testing.assert_allclose(force, pin["force_eV_A"], rtol=1e-9, atol=0)
        print(
            json.dumps(
                dict(
                    pin,
                    position_A=(center + u).tolist(),
                    energy_eV=energy,
                    force_eV_A=force.tolist(),
                )
            )
        )
assert next(pins, None) is None
