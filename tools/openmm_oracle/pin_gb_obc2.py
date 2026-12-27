"""Print external OBC-I or OBC-II observations in nm, elementary charges and kJ/mol."""

import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm


def observe(deck, case, charges, gamma, platform):
    system = mm.System()
    obc1 = "ace_coefficient" in deck
    if obc1:
        from openmm.app.internal.customgbforces import GBSAOBC1Force

        force = GBSAOBC1Force(
            solventDielectric=deck["solvent"],
            soluteDielectric=deck["solute"],
            SA="ACE" if gamma else None,
            kappa=0,
            cutoff=case.get("cutoff"),
        )
    else:
        force = mm.GBSAOBCForce()
        force.setSoluteDielectric(deck["solute"])
        force.setSolventDielectric(deck["solvent"])
        force.setSurfaceAreaEnergy(gamma)
    if "cutoff" in case:
        force.setCutoffDistance(case["cutoff"])
        force.setNonbondedMethod(
            force.CutoffPeriodic if "box" in case else force.CutoffNonPeriodic
        )
    if "box" in case:
        system.setDefaultPeriodicBoxVectors(*(np.eye(3) * case["box"]))
    for (kind, *_), charge in zip(case["atoms"], charges, strict=True):
        system.addParticle(1)
        params = [float(charge), *deck["types"][kind]]
        if obc1:
            force.addParticle(params)
        else:
            force.addParticle(*params)
    if obc1:
        force.finalize()
    if case.get("bond"):
        bond = mm.HarmonicBondForce()
        bond.addBond(0, 1, 0.2, 0)
        system.addForce(bond)
    system.addForce(force)
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    positions = np.array([atom[2:] for atom in case["atoms"]], dtype=float)
    context.setPositions(positions)
    state = context.getState(getEnergy=True, getForces=True)
    forces = state.getForces(asNumpy=True).value_in_unit_system(mm.unit.md_unit_system)
    # Every cluster fits in one image around particle zero.
    delta = positions - positions[0]
    if "box" in case:
        delta -= case["box"] * np.rint(delta / case["box"])
    virial = delta.T @ forces
    return {
        "energy": state.getPotentialEnergy().value_in_unit_system(
            mm.unit.md_unit_system
        ),
        "forces": forces.tolist(),
        "virial": virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck", type=Path)
    parser.add_argument("--platform", choices=["Reference"], default="Reference")
    parser.add_argument("--model", choices=("obc1", "obc2"), default="obc2")
    args = parser.parse_args()
    deck = json.loads(args.deck.read_text())
    metadata = {}
    if args.model == "obc1":
        extra = json.loads(args.deck.with_name("gb_obc1.json").read_text())
        deck["cases"].extend(extra["cases"])
        deck["ace_coefficient"] = extra["ace_coefficient"]
        metadata = {
            "model": "GBSAOBC1Force",
            "ace_coefficient": deck["ace_coefficient"],
        }
    platform = mm.Platform.getPlatformByName(args.platform)
    ion = next(c for c in deck["cases"] if c["name"] == "ion")
    calibration = observe(deck, ion, [1], 0, platform)["energy"]
    k = 2 * calibration * (deck["types"][ion["atoms"][0][0]][0] - 0.009)
    for case in deck["cases"]:
        charges = [atom[1] for atom in case["atoms"]]
        probes = [
            observe(deck, case, q, 0, platform)["energy"] for q in np.eye(len(charges))
        ]
        print(
            json.dumps(
                {
                    **metadata,
                    **(
                        {
                            "method": "CutoffPeriodic"
                            if "box" in case
                            else "CutoffNonPeriodic"
                            if "cutoff" in case
                            else "NoCutoff"
                        }
                        if metadata
                        else {}
                    ),
                    "version": mm.version.full_version,
                    "revision": mm.version.git_revision,
                    "platform": platform.getName(),
                    "units": "nm kJ/mol e",
                    "name": case["name"],
                    "calibration": calibration,
                    "K": k,
                    "probes": probes,
                    "radii": [k / (2 * e) for e in probes],
                    "total": observe(deck, case, charges, deck["gamma"], platform),
                    "polar": observe(deck, case, charges, 0, platform),
                    "ace": observe(
                        deck, case, [0] * len(charges), deck["gamma"], platform
                    ),
                },
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
