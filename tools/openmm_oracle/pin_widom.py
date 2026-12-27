"""Ghost-only Widom energies in nm and kJ/mol, one reduced unit each."""

import argparse
import json
from pathlib import Path

import openmm as mm
from openmm import unit


def context(deck, count, platform, shifted):
    """Use one interaction group to exclude the entire host self energy."""
    system = mm.System()
    length = deck["box"]
    system.setDefaultPeriodicBoxVectors((length, 0, 0), (0, length, 0), (0, 0, length))
    shift = "-(s/rc)^12+(s/rc)^6" if shifted else ""
    pair = mm.CustomNonbondedForce(f"4*eps*((s/r)^12-(s/r)^6{shift})")
    for key, field in [("eps", "epsilon"), ("s", "sigma"), ("rc", "cutoff")]:
        pair.addGlobalParameter(key, deck[field])
    pair.setNonbondedMethod(pair.CutoffPeriodic)
    pair.setCutoffDistance(deck["cutoff"])
    pair.setUseSwitchingFunction(False)
    pair.setUseLongRangeCorrection(False)
    for _ in range(count + 1):
        system.addParticle(1)
        pair.addParticle([])
    pair.addInteractionGroup({count}, set(range(count)))
    system.addForce(pair)
    return mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--platform", default="Reference")
    args = parser.parse_args()
    deck = json.loads(args.input.read_text())
    site = [x / 2**64 * deck["box"] for x in deck["draws"]]
    for name, case in deck["cases"].items():
        record = dict(version=mm.version.full_version, platform=args.platform, case=name)
        for key in ("shifted", "unshifted"):
            ctx = context(deck, len(case["positions"]), args.platform, key == "shifted")
            ctx.setPositions([*case["positions"], site])
            record[key] = (
                ctx.getState(getEnergy=True)
                .getPotentialEnergy()
                .value_in_unit(unit.kilojoule_per_mole)
            )
            del ctx
        print(json.dumps(record))
