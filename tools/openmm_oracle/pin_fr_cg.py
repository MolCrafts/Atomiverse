"""Print OpenMM Reference energies and forces at prescribed Cartesian coordinates."""

import json
import sys
from pathlib import Path

import openmm as mm
from openmm import unit

KJ_MOL_PER_EV = 96.48533212331002
deck = json.loads(Path(sys.argv[1]).read_text())
for case in deck["cases"]:
    system = mm.System()
    system.addParticle(1)
    if "expression_eV" in case:
        well = mm.CustomExternalForce("ev*(" + case["expression_eV"] + ")")
        well.addGlobalParameter("ev", KJ_MOL_PER_EV)
        for name, value in case["parameters"].items():
            well.addGlobalParameter(name, value)
    else:
        well = mm.CustomExternalForce("0.5*(kx*(x-x0)^2+ky*(y-y0)^2+kz*(z-z0)^2)")
        for axis, center, spring in zip(
            "xyz", deck["center_A"], case["spring_eV_A2"], strict=True
        ):
            well.addGlobalParameter(axis + "0", center / 10)
            well.addGlobalParameter("k" + axis, spring * 100 * KJ_MOL_PER_EV)
    well.addParticle(0, [])
    system.addForce(well)
    context = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
    )
    for step, position in enumerate(case["positions_A"]):
        context.setPositions([position] * unit.angstrom)
        state = context.getState(energy=True, forces=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        force = state.getForces().value_in_unit(
            unit.kilojoule_per_mole / unit.angstrom
        )[0]
        print(
            json.dumps(
                {
                    "openmm": mm.version.full_version,
                    "case": case["name"],
                    "step": step,
                    "position_A": position,
                    "energy_eV": energy / KJ_MOL_PER_EV,
                    "force_eV_A": [f / KJ_MOL_PER_EV for f in force],
                },
                allow_nan=False,
            )
        )
    del context
