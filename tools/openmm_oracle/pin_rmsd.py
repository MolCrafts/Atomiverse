"""Print OpenMM RMSD restraint pins in angstrom, eV and eV/angstrom."""

import argparse
import json
from pathlib import Path

import openmm as mm
from openmm import unit

KJ_MOL_PER_EV = 96.48533212331002


def pin(case, platform):
    tags, positions = zip(*[(tag, xyz) for tag, *xyz in sorted(case["current"])])
    ref = {tag: xyz for tag, *xyz in case["reference"]}
    if (
        len(set(tags)) != len(tags)
        or len(ref) != len(case["reference"])
        or not ref
        or not ref.keys() <= set(tags)
    ):
        raise ValueError("Expected unique tags and a nonempty reference subset")
    selected = [i for i, tag in enumerate(tags) if tag in ref]
    reference = [ref.get(tag, xyz) for tag, xyz in zip(tags, positions)]
    rmsd = mm.RMSDForce(
        reference * unit.angstrom, [] if len(tags) == len(ref) else selected
    )
    bias = mm.CustomCVForce("0.5*k*(r-r0)^2")
    bias.addCollectiveVariable("r", rmsd)
    bias.addGlobalParameter("k", case["k"] * KJ_MOL_PER_EV * 100)
    bias.addGlobalParameter("r0", case["center"] / 10)
    system = mm.System()
    for _ in tags:
        system.addParticle(1 * unit.dalton)
    system.addForce(bias)
    context = mm.Context(system, mm.VerletIntegrator(1 * unit.femtosecond), platform)
    if context.getPlatform().getName() != "Reference":
        raise RuntimeError("Expected the OpenMM Reference platform")
    context.setPositions(list(positions) * unit.angstrom)
    state = context.getState(getEnergy=True, getForces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    forces = state.getForces().value_in_unit(unit.kilojoule_per_mole / unit.angstrom)
    result = {
        "version": mm.__version__,
        "platform": platform.getName(),
        "case": case["case"],
        "tags": tags,
        "rmsd": bias.getCollectiveVariableValues(context)[0] * 10,
        "energy": energy / KJ_MOL_PER_EV,
        "forces": [[x / KJ_MOL_PER_EV for x in row] for row in forces],
    }
    if result["rmsd"] < 0 or energy < 0 or len(forces) != len(tags):
        raise ValueError("Invalid RMSD restraint output")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--platform", choices=["Reference"], required=True)
    args = parser.parse_args()
    for item in json.loads(args.input.read_text()):
        pin(item, mm.Platform.getPlatformByName(args.platform))
