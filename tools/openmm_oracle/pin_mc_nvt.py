"""Score periodic NVT candidates in nm and kJ/mol with OpenMM."""

import argparse
import json
from pathlib import Path

import openmm as mm
from openmm import unit
from pin_cbmc import context

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--platform", default="Reference")
    args = parser.parse_args()
    deck = json.loads(args.input.read_text())
    ctx = context(deck, args.platform, shifted=True)
    for case, trial in deck["cases"].items():
        points = [deck["positions"][0], trial["end"]]
        ctx.setPositions(points)
        state = ctx.getState(getEnergy=True, getForces=True)
        energy = unit.kilojoule_per_mole
        print(
            json.dumps(
                dict(
                    version=mm.version.full_version,
                    platform=ctx.getPlatform().getName(),
                    case=case,
                    coordinates=points,
                    energy=state.getPotentialEnergy().value_in_unit(energy),
                    forces=state.getForces(asNumpy=True)
                    .value_in_unit(energy / unit.nanometer)
                    .tolist(),
                ),
                allow_nan=False,
            )
        )
