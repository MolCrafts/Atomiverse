"""OpenMM energies for a prescribed swap of two terminal sites."""

import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

from pin_umbrella import KJ_MOL_PER_EV


def pin(deck, case, platform):
    system = mm.System()
    box = deck["box"] / 10
    system.setDefaultPeriodicBoxVectors(*np.eye(3) * box)
    bonds = mm.HarmonicBondForce()
    bonds.setUsesPeriodicBoundaryConditions(case["periodic"])
    for a, b in deck["bonds"]:
        bonds.addBond(a, b, deck["r0"] / 10, 200 * KJ_MOL_PER_EV * deck["K"])
    system.addForce(bonds)
    field = mm.CustomExternalForce("-q*(ex*x+ey*y+ez*z)")
    field.setForceGroup(1)
    field.addPerParticleParameter("q")
    for axis, value in zip("xyz", case["field"]):
        field.addGlobalParameter("e" + axis, value * 10 * KJ_MOL_PER_EV)
    for i, charge in enumerate(deck["charges"]):
        system.addParticle(1)
        field.addParticle(i, [charge])
    system.addForce(field)
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    result = dict(
        version=mm.version.version,
        platform=platform.getName(),
        case=case["name"],
        units="eV",
    )
    images = np.asarray(case["images"])
    for state in ("initial", "exchanged"):
        context.setPositions(np.asarray(case[state]) / 10 + box * images)
        result[state] = {}
        for key, mask in (("bond", 1), ("field", 2), ("total", 3)):
            energy = context.getState(energy=True, groups=mask).getPotentialEnergy()
            result[state][key] = (
                energy.value_in_unit(unit.kilojoule_per_mole) / KJ_MOL_PER_EV
            )
        images = images[::-1]
    result["delta"] = {
        key: result["exchanged"][key] - value
        for key, value in result["initial"].items()
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", default="Reference")
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    deck = json.loads(args.input.read_text())
    for case in deck["cases"]:
        print(json.dumps(pin(deck, case, mm.Platform.getPlatformByName(args.platform))))
