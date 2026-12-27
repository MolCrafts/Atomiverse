"""Evaluate prescribed string coordinates with OpenMM, without moving particles."""

import json
import sys
from pathlib import Path

import openmm as mm
from openmm import unit

deck = json.loads(Path(sys.argv[1]).read_text())
platform = mm.Platform.getPlatformByName(deck["platform"])
for case in deck["cases"]:
    system = mm.System()
    force = mm.CustomExternalForce(deck["expressions"][case["surface"]])
    for i in range(len(case["initial"][0])):
        system.addParticle(1)
        force.addParticle(i, [])
    system.addForce(force)
    if "coupling" in case:
        links = mm.HarmonicBondForce()
        for i in range(1, system.getNumParticles()):
            links.addBond(i - 1, i, 0, case["coupling"])
        system.addForce(links)
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    for phase in ("initial", "probes"):
        for index, positions in enumerate(case.get(phase, [])):
            context.setPositions(positions * unit.nanometer)
            state = context.getState(energy=True, forces=True)
            print(
                json.dumps(
                    dict(
                        openmm=mm.version.full_version,
                        platform=platform.getName(),
                        case=case["name"],
                        phase=phase,
                        index=index,
                        positions=positions,
                        energy=state.getPotentialEnergy().value_in_unit(
                            unit.kilojoule_per_mole
                        ),
                        forces=state.getForces(asNumpy=True)
                        .value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
                        .tolist(),
                    ),
                    allow_nan=False,
                )
            )
    del context
