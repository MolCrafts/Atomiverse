"""Print force-free Reference Verlet and velocity constraint pins by tag."""

import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit


def pin(deck, case, platform):
    x = np.array(deck["positions"], dtype=float)
    x[:, 0] += case.get("shift_x", 0)
    v = np.array(deck["velocities"])
    system = mm.System()
    for mass in deck["mass"]:
        system.addParticle(mass * unit.dalton)
    edges = [(i, j, 0) for i, j in deck["chain"]]
    if "bond" in case:
        edges.append((*case["bond"], 0))
    if "angle" in case:
        i, center, j = case["angle"]
        edges.append((i, j, center))
    constraints = []
    for i, j, center in edges:
        d = np.linalg.norm(x[i - 1] - x[j - 1])
        system.addConstraint(i - 1, j - 1, d * unit.nanometer)
        constraints.append([i, j, center, d])

    dt = deck["dt"]
    tolerance = 1e-13
    integrator = mm.VerletIntegrator(dt * unit.picosecond)
    integrator.setConstraintTolerance(tolerance)
    context = mm.Context(system, integrator, platform)
    speed = unit.nanometer / unit.picosecond
    context.setPositions(x * unit.nanometer)
    context.setVelocities(v * speed)
    integrator.step(1)
    state = context.getState(positions=True, velocities=True, energy=True, forces=True)
    y = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    intermediate = state.getVelocities(asNumpy=True).value_in_unit(speed)
    context.applyVelocityConstraints(tolerance)
    projected = (
        context.getState(velocities=True)
        .getVelocities(asNumpy=True)
        .value_in_unit(speed)
    )
    for i, j, _, d in constraints:
        r = y[i - 1] - y[j - 1]
        dv = projected[i - 1] - projected[j - 1]
        # CCMA's position tolerance is on distance, not squared distance.
        if abs(np.linalg.norm(r) / d - 1) > tolerance or abs(r @ dv) / d**2 > tolerance:
            raise ValueError(f"{case['name']} failed constraint {i}-{j}")
    energy = unit.kilojoule_per_mole
    return {
        "name": case["name"],
        "version": mm.__version__,
        "platform": platform.getName(),
        "units": "nm ps Da kJ/mol",
        "dt": dt,
        "tolerance": tolerance,
        "mass": deck["mass"],
        "constraints": constraints,
        "x": x.tolist(),
        "v": v.tolist(),
        "positions": y.tolist(),
        "intermediate": intermediate.tolist(),
        "velocities": projected.tolist(),
        "potential": state.getPotentialEnergy().value_in_unit(energy),
        "forces": state.getForces(asNumpy=True)
        .value_in_unit(energy / unit.nanometer)
        .tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--platform", choices=["Reference"], default="Reference")
    args = parser.parse_args()
    deck = json.loads(args.input.read_text())
    platform = mm.Platform.getPlatformByName(args.platform)
    for case in deck["cases"]:
        print(json.dumps(pin(deck, case, platform), allow_nan=False))
