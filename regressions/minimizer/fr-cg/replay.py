"""Replay the archived OpenMM quadratic through the public optimizer."""

import argparse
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
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
device = parser.parse_args().device
records = list(map(json.loads, (here / "openmm.jsonl").read_text().splitlines()))
assert len(records) == 10
pins = iter(records)
alpha = {"anisotropic": 0.25, "isotropic": 1, "stationary": 1, "restart": 3}
for case in deck["cases"]:
    name = case["name"]
    center = np.array(deck["center_A"])
    positions = np.array(case["positions_A"], dtype=float)
    offsets = np.diag(4 + positions[0] - center)
    initial = 20 + np.vstack((-offsets, offsets))
    drivers = {}
    for backend in ("cpu", "cuda") if device == "cuda" else ("cpu",):
        opt = Minimize(device=backend, units="metal")
        opt.set_optimizer(CG(alpha[name], fixed_fletcher_reeves=True))
        opt.set_evaluator(
            Harmonic((np.array(case["spring_eV_A2"]) / 4).tolist(), [8.0] * 3)
        )
        drivers[backend] = opt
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
        pin = next(pins)
        assert (name, budget) == (pin["case"], pin["step"])
        u = expected - center
        axial = -np.array(case["spring_eV_A2"]) * u
        reference = {
            "energy": 2 * pin["energy_eV"],
            "forces": np.vstack((-np.diag(axial), np.diag(axial))),
            "stress": np.r_[(8 + 2 * u) * axial, np.zeros(3)],
        }
        for backend, opt in drivers.items():
            sample = frame.copy()
            result = opt.run(sample, budget)
            assert result.iterations == budget
            atoms = sample["atoms"]
            xyz = np.column_stack([atoms[a] for a in "xyz"])
            forces = np.column_stack([atoms["f" + a] for a in "xyz"])
            actual = {
                "energy": sample.meta["energy"],
                "forces": forces,
                "stress": np.asarray(sample.meta["stress"]),
            }
            observed = np.diag(xyz[3:] - xyz[:3]) / 2 - 4
            direction = (observed - previous) / alpha[name]
            print(
                json.dumps(
                    dict(
                        pin,
                        device=backend,
                        iterations=result.iterations,
                        budget=budget,
                        xyz=xyz,
                        direction=direction if budget else None,
                        **actual,
                    ),
                    default=lambda a: a.tolist(),
                    allow_nan=False,
                ),
                flush=True,
            )
            offsets = np.diag(4 + u)
            np.testing.assert_array_equal(
                xyz,
                20 + np.vstack((-offsets, offsets)),
                err_msg=f"{name} step {budget}",
            )
            np.testing.assert_array_equal(center + observed, pin["position_A"])
            if budget:
                target = (expected - positions[budget - 1]) / alpha[name]
                np.testing.assert_allclose(direction, target, rtol=1e-11, atol=0)
            np.testing.assert_allclose(
                np.diag(forces[3:]), pin["force_eV_A"], rtol=1e-9, atol=0
            )
            for key, value in actual.items():
                np.testing.assert_allclose(value, reference[key], rtol=1e-9, atol=0)
                if backend == "cuda":
                    np.testing.assert_allclose(value, cpu[key], rtol=1e-9, atol=0)
            if backend == "cpu":
                cpu = actual
        previous = observed
    if name == "stationary":
        for backend, opt in drivers.items():
            result = opt.run(frame.copy(), 2**40)
            print(
                json.dumps(
                    dict(
                        device=backend,
                        case=name,
                        budget=2**40,
                        iterations=result.iterations,
                        reason=result.stop_reason,
                    )
                )
            )
            assert result.converged and result.stop_reason == "force_converged"
            # The first energy difference needs two completed steps.
            assert result.iterations == 2
assert next(pins, None) is None
