"""Print physical observables and independent projections on OpenMM Reference."""

import json
import sys
from pathlib import Path

import openmm as mm
from openmm import unit

KJ_MOL_PER_EV = 96.48533212331002
platform = mm.Platform.getPlatformByName("Reference")
tol = 1e-12
for case in json.loads(Path(sys.argv[1]).read_text()):
    anchors = case["anchors_A"]
    n = len(anchors)
    system = mm.System()
    bonds = mm.HarmonicBondForce()
    for i in range(2 * n):
        system.addParticle(12 if i < n else 0)
    for i in range(n):
        bonds.addBond(i, i + n, 0, case["k_eV_A2"] * 100 * KJ_MOL_PER_EV)
        if i:
            system.addConstraint(i - 1, i, case["d_A"] * 0.1)
    system.addForce(bonds)
    integrator = mm.VerletIntegrator(0.001)
    integrator.setConstraintTolerance(tol)
    context = mm.Context(system, integrator, platform)
    for operation in ("minimum", "project", "minimize", "tangent"):
        key = {"minimum": "minimum_A", "tangent": "tilted_A"}.get(operation, "start_A")
        if key not in case:
            continue
        context.setPositions((case[key] + anchors) * unit.angstrom)
        if operation == "project":
            context.applyConstraints(tol)
        if operation == "minimize":
            mm.LocalEnergyMinimizer.minimize(context, 1e-9, 1000)
        if operation == "tangent":
            # Numerical mobile forces in eV/A as velocities in nm/ps.
            context.setVelocities([[0.5, -1, -1], [-0.5, 1, 1], [0, 0, 0], [0, 0, 0]])
            context.applyVelocityConstraints(tol)
        state = context.getState(
            positions=True, forces=True, energy=True, velocities=True
        )
        print(
            json.dumps(
                {
                    "openmm": mm.__version__,
                    "platform": platform.getName(),
                    "input": case,
                    "operation": operation,
                    "constraint_tol": tol,
                    "minimize_tol_kJ_mol_nm": 1e-9,
                    "xyz_A": state.getPositions(asNumpy=True)
                    .value_in_unit(unit.angstrom)
                    .tolist(),
                    "energy_eV": state.getPotentialEnergy().value_in_unit(
                        unit.kilojoule_per_mole
                    )
                    / KJ_MOL_PER_EV,
                    "force_eV_A": (
                        state.getForces(asNumpy=True).value_in_unit(
                            unit.kilojoule_per_mole / unit.nanometer
                        )
                        / (10 * KJ_MOL_PER_EV)
                    ).tolist(),
                    "velocity_nm_ps": state.getVelocities(asNumpy=True)
                    .value_in_unit(unit.nanometer / unit.picosecond)
                    .tolist()
                    if operation == "tangent"
                    else None,
                }
            )
        )
