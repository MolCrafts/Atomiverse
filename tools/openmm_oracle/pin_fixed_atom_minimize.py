"""Print OpenMM Reference massless-anchor minima for a JSON bond deck."""
import json
import sys
from pathlib import Path

import openmm as mm
from openmm import unit

KJ_MOL_PER_EV = 96.48533212331002
platform = mm.Platform.getPlatformByName("Reference")
for case in json.loads(Path(sys.argv[1]).read_text()):
    system = mm.System()
    for fixed in case["fixed"]:
        system.addParticle(0 if fixed else 12)
    bonds = mm.HarmonicBondForce()
    for i, j, k in case["bonds_eV_A2"]:
        bonds.addBond(i, j, 0, 2 * k * KJ_MOL_PER_EV * 100)
    system.addForce(bonds)
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    context.setPositions(case["xyz_A"] * unit.angstrom)
    mm.LocalEnergyMinimizer.minimize(context, 1e-9, 1000)
    state = context.getState(positions=True, energy=True, forces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    xyz = state.getPositions(asNumpy=True)
    force = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    print(json.dumps(dict(case=case["case"], openmm=mm.__version__, platform=platform.getName(),
                          xyz_nm=xyz.value_in_unit(unit.nanometer).tolist(),
                          energy_kJ_mol=energy, force_kJ_mol_nm=force.tolist(),
                          xyz_A=xyz.value_in_unit(unit.angstrom).tolist(),
                          energy_eV=energy / KJ_MOL_PER_EV,
                          force_eV_A=(force / (10 * KJ_MOL_PER_EV)).tolist())))
