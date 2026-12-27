"""Print nuclear–site cross energies and reciprocal forces from OpenMM."""

import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck", type=Path)
    parser.add_argument("--platform", choices=["Reference"], default="Reference")
    args = parser.parse_args()
    deck = json.loads(args.deck.read_text())
    platform = mm.Platform.getPlatformByName(args.platform)
    k = deck["hartree_eV"] / deck["bohr_per_A"] * deck["kJ_mol_per_eV"] / 10
    for case in deck["cases"]:
        system = mm.System()
        force = mm.CustomNonbondedForce("K*q1*q2/r")
        force.addGlobalParameter("K", k)
        force.addPerParticleParameter("q")
        for z, q, qm in zip(
            case["atomic_number"], case["charge_e"], case["qm"], strict=True
        ):
            system.addParticle(1)
            force.addParticle([z if qm else q])
        # The deck fixes whole sites independently of the engine's cutoff logic.
        force.addInteractionGroup(case["qm_rows"], case["selected_mm_rows"])
        force.setNonbondedMethod(force.NoCutoff)
        system.addForce(force)
        context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
        context.setPositions(np.asarray(case["xyz_A"]) * unit.angstrom)
        state = context.getState(energy=True, forces=True)
        kj = unit.kilojoule_per_mole
        print(
            json.dumps(
                {
                    "case": case["id"],
                    "full_version": mm.version.full_version,
                    "git_revision": mm.version.git_revision,
                    "platform": platform.getName(),
                    "K_kJ_mol_nm_per_e2": k,
                    "energy_kJ_mol": state.getPotentialEnergy().value_in_unit(kj),
                    "forces_kJ_mol_per_nm": state.getForces(asNumpy=True)
                    .value_in_unit(kj / unit.nanometer)
                    .tolist(),
                },
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
