"""Replay pin_conq.py through public MD, including split and uninterrupted runs."""

import json
import math
import sys

import molpy
import numpy as np
from atomiverse import units
from atomiverse.md import MD, ConstPotBO, FixEfield
from atomiverse.md.integrator import VelocityVerlet


def replay(pin, *, stop=None, perturb=False):
    positions = list(pin["sites"])
    types = list(pin["types"])
    charges = [0.0] * len(types)
    if pin["ion"]:
        positions.append(pin["ion"])
        types.append(3)
        charges.append(pin["ion_charge"])
    atoms = molpy.Block()
    for axis, column in zip("xyz", zip(*positions)):
        atoms.insert(axis, np.array(column, dtype=float))
        velocity = np.zeros(len(types))
        if axis == "z":
            velocity[-1] = pin["vz"]
        atoms.insert("v" + axis, velocity)
    atoms.insert("mass", np.ones(len(types)))
    atoms.insert("type_id", np.array(types, dtype=np.uint32))
    atoms.insert("charge", np.array(charges))
    frame = molpy.Frame()
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(pin["box"])
    units.annotate(frame, pin["units"])
    sim = MD(units=pin["units"])
    sim.set_integrator(VelocityVerlet(pin["dt"]))
    sim.set_evaluator(FixEfield(0, 0, 0))
    qa, qb = pin["targets"]
    bo = ConstPotBO(pin["eta"])
    bo.add_electrode_charge(1, qa + (0.01 if perturb else 0)).add_electrode_charge(
        2, qb
    )
    sim.set_observer(bo)
    contiguous = stop is not None
    for ref in pin["trace"]:
        step = ref["step"]
        if contiguous and step != stop:
            continue
        sim.run(frame, step if contiguous else int(step > 0))
        actual = np.asarray(frame["atoms"]["charge"])
        q = actual[: len(pin["types"])]
        psi = [bo.electrode_potential(i) for i in range(2)]
        totals = [bo.total_charge(i) for i in range(2)]
        sums = [math.fsum(q[np.array(pin["types"]) == t]) for t in (1, 2)]
        residuals = [
            math.fsum(v * charge for v, charge in zip(row, q)) + b - psi[t - 1]
            for row, b, t in zip(pin["matrix"], ref["b"], pin["types"])
        ]
        expected = ref["q"] + ([pin["ion_charge"]] if pin["ion"] else [])
        errors = {}
        for key, values, target, tol in (
            ("site", actual, expected, 1e-13),
            ("total", totals + sums, pin["targets"] * 2, 1e-13),
            ("potential", psi + [bo.delta_psi], ref["psi"] + [ref["delta"]], 1e-12),
            ("residual", residuals + [bo.solve_residual], [0] * (len(q) + 1), 1e-10),
        ):
            error = np.max(np.abs(np.asarray(values) - target))
            if not math.isfinite(error) or error > tol:
                raise AssertionError((key, pin["case"], step, values, target))
            errors[key] = float(error)
        print(
            json.dumps(
                dict(
                    case=pin["case"],
                    contiguous=contiguous,
                    step=step,
                    reported=bo.solve_residual,
                    errors=errors,
                )
            )
        )


pins = [json.loads(line) for line in sys.stdin]
if [(p["case"], len(p["trace"])) for p in pins] != [
    ("pair", 1),
    ("asymmetric", 1),
    ("aligned", 1),
    ("ion", 4),
]:
    raise ValueError("Incomplete conq pin set")
for pin in pins:
    replay(pin)
for step in range(1, 4):
    replay(pins[-1], stop=step)
try:
    replay(pins[0], perturb=True)
except AssertionError as exc:
    if exc.args[0][0] != "site":
        raise
    print(json.dumps({"negative_control": "altered target rejected at site charge"}))
else:
    raise AssertionError("Altered target passed the original pin")
