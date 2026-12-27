"""Print physical energies and forces in metal units for a three-image band."""

import json
import sys
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

KJ_MOL_PER_EV = 96.48533212331002
deck = json.loads(Path(sys.argv[1]).read_text())
for style in ("harmonic", "class2"):
    system = mm.System()
    for tag in deck["tags"]:
        system.addParticle(1)
    if style == "harmonic":
        force = mm.HarmonicBondForce()
    else:
        force = mm.CustomBondForce("k2*q^2+k3*q^3+k4*q^4; q=10*r-r0")
        for key in ("r0", "k2", "k3", "k4"):
            force.addPerBondParameter(key)
    for i, j, kind in deck["bonds"]:
        index, r0, k2, k3, k4 = deck["coefficients"][kind - 1]
        assert index == kind
        if style == "harmonic":
            force.addBond(i, j, r0 / 10, 200 * k2 * KJ_MOL_PER_EV)
        else:
            force.addBond(i, j, [r0, *(k * KJ_MOL_PER_EV for k in (k2, k3, k4))])
    system.addForce(force)
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    for xyz in np.linspace(deck["initial_A"], deck["final_A"], 3):
        context.setPositions(xyz * unit.angstrom)
        state = context.getState(energy=True, forces=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        forces = state.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.angstrom
        )
        print(
            json.dumps(
                {
                    "openmm": mm.version.full_version,
                    "style": style,
                    "xyz_A": xyz.tolist(),
                    "energy_eV": energy / KJ_MOL_PER_EV,
                    "force_eV_A": (forces / KJ_MOL_PER_EV).tolist(),
                }
            )
        )
