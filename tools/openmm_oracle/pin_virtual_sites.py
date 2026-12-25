"""Pin ReferenceVirtualSites on whole molecules, optionally at MD snapshots."""

import json
import sys
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

KJ_MOL_PER_EV = 96.48533212331002
platform = mm.Platform.getPlatformByName("Reference")
deck = json.loads(Path(sys.argv[1]).read_text())
physical = [i for i in range(len(deck["tags"])) if i % 7 < 4]
axes = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
snapshots = [{"case": name, "step": 0} for name in deck["boxes_A"]]
if len(sys.argv) > 2:
    snapshots = [
        json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()
    ]
for snap in snapshots:
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(
        *(mm.Vec3(*v) * unit.angstrom for v in deck["boxes_A"][snap["case"]])
    )
    bonds = mm.HarmonicBondForce()
    bonds.setUsesPeriodicBoundaryConditions(True)
    for i in range(len(deck["tags"])):
        system.addParticle(12 if i in physical else 0)
    for i in range(0, len(deck["tags"]), 7):
        a = deck["alpha"]
        system.setVirtualSite(
            i + 4, mm.ThreeParticleAverageSite(i, i + 1, i + 2, 1 - a, a / 2, a / 2)
        )
        for j, (a, b, c) in enumerate(deck["out_of_plane"], 5):
            system.setVirtualSite(
                i + j, mm.OutOfPlaneSite(i, i + 1, i + 2, a, b, 10 * c)
            )
        for j, k, spring, r0 in deck["bonds_local_i_j_K_eV_A2_r0_A"]:
            bonds.addBond(i + j, i + k, r0 / 10, 200 * spring * KJ_MOL_PER_EV)
    system.addForce(bonds)
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    xyz = np.zeros((len(deck["tags"]), 3))
    xyz[physical] = deck["physical_A"]
    if snap["step"]:
        xyz[physical] = np.array(snap["xyz_A"])[physical]
    context.setPositions(xyz * unit.angstrom)
    context.computeVirtualSites()
    state = context.getState(positions=True, energy=True, forces=True)
    force = state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    ) / (10 * KJ_MOL_PER_EV)
    pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    moment = pos[physical].T @ force[physical]
    strain = []
    for i, j in axes:
        energies = []
        for h in (1e-5, -1e-5):
            moved = xyz.copy()
            moved[:, j] += h * xyz[:, i]
            context.setPositions(moved * unit.angstrom)
            context.computeVirtualSites()
            energies.append(
                context.getState(energy=True)
                .getPotentialEnergy()
                .value_in_unit(unit.kilojoule_per_mole)
                / KJ_MOL_PER_EV
            )
        strain.append(energies)
    print(
        json.dumps(
            {
                "case": snap["case"],
                "step": snap["step"],
                "openmm": mm.__version__,
                "platform": platform.getName(),
                "tags": deck["tags"],
                "xyz_A": pos.tolist(),
                "force_eV_A": force.tolist(),
                "energy_eV": state.getPotentialEnergy().value_in_unit(
                    unit.kilojoule_per_mole
                )
                / KJ_MOL_PER_EV,
                "total_eV_A": force[physical].sum(axis=0).tolist(),
                "torque_eV": np.cross(pos[physical], force[physical])
                .sum(axis=0)
                .tolist(),
                "virial_eV": [float(moment[i, j]) for i, j in axes],
                "strain_plus_minus_eV": strain,
            }
        )
    )
