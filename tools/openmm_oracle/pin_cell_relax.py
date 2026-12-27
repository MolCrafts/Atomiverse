"""Evaluate prescribed periodic cell geometries on OpenMM Reference."""

import json
import sys
from pathlib import Path

import openmm as mm
from openmm import unit

KJ_MOL_PER_EV = 96.48533212331002
platform = mm.Platform.getPlatformByName("Reference")
for case in json.loads(Path(sys.argv[1]).read_text()):
    system = mm.System()
    for _ in case["xyz_A"]:
        system.addParticle(12)
    if "vectors_A" in case:
        system.setDefaultPeriodicBoxVectors(*(case["vectors_A"] * unit.angstrom))
    else:
        a, b, c = (length / 10 for length in case["box_A"])
        system.setDefaultPeriodicBoxVectors((a, 0, 0), (0, b, 0), (0, 0, c))
    if "K_eV_A2" in case:
        bonds = mm.HarmonicBondForce()
        bonds.setUsesPeriodicBoundaryConditions(True)
        for i, j in case.get("bonds", [(0, 1)]):
            bonds.addBond(
                i, j, case["r0_A"] / 10, 200 * case["K_eV_A2"] * KJ_MOL_PER_EV
            )
        system.addForce(bonds)
    else:
        lj = mm.NonbondedForce()
        lj.setNonbondedMethod(lj.CutoffPeriodic)
        lj.setCutoffDistance(case["cutoff_A"] / 10)
        lj.setUseSwitchingFunction(False)
        lj.setUseDispersionCorrection(False)
        for _ in range(2):
            lj.addParticle(0, case["sigma_A"] / 10, case["epsilon_eV"] * KJ_MOL_PER_EV)
        system.addForce(lj)

    context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    context.setPositions(case["xyz_A"] * unit.angstrom)
    state = context.getState(getEnergy=True, getForces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    forces = state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    )
    print(
        json.dumps(
            {
                **case,
                "openmm": mm.version.full_version,
                "revision": mm.version.git_revision,
                "platform": platform.getName(),
                "energy_kJ_mol": energy,
                "force_kJ_mol_nm": forces.tolist(),
                "energy_eV": energy / KJ_MOL_PER_EV,
                "force_eV_A": (forces / (10 * KJ_MOL_PER_EV)).tolist(),
            },
            allow_nan=False,
        )
    )
    del context
