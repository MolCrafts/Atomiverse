"""Periodic CBMC trial energies. One LJ length unit = 1 nm, energy = 1 kJ/mol."""

import argparse
import json
from pathlib import Path

import openmm as mm
from openmm import unit


def context(deck, platform, shifted):
    system = mm.System()
    length = deck["box"]
    system.setDefaultPeriodicBoxVectors((length, 0, 0), (0, length, 0), (0, 0, length))
    bond = mm.HarmonicBondForce()
    bond.setUsesPeriodicBoundaryConditions(True)
    system.addForce(bond)
    if shifted:
        pair = mm.CustomNonbondedForce("4*eps*((s/r)^12-(s/r)^6-(s/rc)^12+(s/rc)^6)")
        for key, field in [("eps", "epsilon"), ("s", "sigma"), ("rc", "cutoff")]:
            pair.addGlobalParameter(key, deck[field])
        pair.setUseLongRangeCorrection(False)
    else:
        pair = mm.NonbondedForce()
        pair.setUseDispersionCorrection(False)
    pair.setNonbondedMethod(pair.CutoffPeriodic)
    pair.setCutoffDistance(deck["cutoff"])
    pair.setForceGroup(1)
    system.addForce(pair)
    for _ in deck["positions"]:
        system.addParticle(1)
        if shifted:
            pair.addParticle([])
        else:
            pair.addParticle(0, deck["sigma"], deck["epsilon"])
    for i, j in deck["bonds"]:
        bond.addBond(i, j, deck["r0"], 2 * deck["K"])
    return mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform)
    )


def configurations(deck):
    yield "initial", 0, "-", 0, deck["positions"]
    for case, data in deck["cases"].items():
        for stage, pool in enumerate(data["pools"], 1):
            for index, moving in enumerate(pool):
                points = deck["positions"].copy()
                points[1:3] = moving
                yield case, stage, "FR"[index // 2], index % 2, points


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--platform", default="Reference")
    args = parser.parse_args()
    deck = json.loads(args.input.read_text())
    for shifted in (True, False):
        ctx = context(deck, args.platform, shifted)
        for case, stage, direction, candidate, points in configurations(deck):
            ctx.setPositions(points)
            bonded, lj = [
                ctx.getState(getEnergy=True, groups={g})
                .getPotentialEnergy()
                .value_in_unit(unit.kilojoule_per_mole)
                for g in range(2)
            ]
            print(
                json.dumps(
                    dict(
                        version=mm.version.full_version,
                        platform=args.platform,
                        case=case,
                        stage=stage,
                        direction=direction,
                        candidate=candidate,
                        shifted=shifted,
                        units="kJ/mol",
                        bonded=bonded,
                        lj=lj,
                    )
                )
            )
