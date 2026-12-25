"""Print OpenMM displacement samples and PySCF modes for supplied curvature blocks."""

import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm
import pyscf
from openmm import unit
from pyscf.data import nist
from pyscf.hessian.thermo import harmonic_analysis


def pin(case, platform, step):
    # Exact SI definitions of the electron volt and mole.
    kj_mol = 1.602176634e-19 * 6.02214076e23 / 1000
    system = mm.System()
    for mass in case["mass"]:
        system.addParticle(mass)
    bonds = mm.HarmonicBondForce()
    for i, j in case["edges"]:
        bonds.addBond(i, j, case["rest"] / 10, case["k"] * kj_mol * 100)
    system.addForce(bonds)
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    xyz = np.array(case["xyz"], dtype=float)
    info = {
        "id": case["id"],
        "openmm": mm.version.full_version,
        "revision": mm.version.git_revision,
        "platform": platform.getName(),
        "nm_per_angstrom": 0.1,
        "kj_mol_per_ev": kj_mol,
    }
    for c in range(-1, xyz.size):
        for delta in [0] if c == -1 else [step, -step]:
            displaced = xyz.copy()
            displaced.flat[c] += delta
            context.setPositions(displaced / 10)
            state = context.getState(energy=True, forces=True)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            forces = state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            )
            print(
                json.dumps(
                    dict(
                        **info,
                        coordinate=c,
                        delta_angstrom=delta,
                        energy_ev=energy / kj_mol,
                        force_ev_angstrom=(forces / (10 * kj_mol)).tolist(),
                    ),
                    allow_nan=False,
                )
            )

    if "curvature" in case:
        mol = pyscf.gto.M(
            atom=list(zip(case["Z"], xyz)),
            unit="Angstrom",
            spin=sum(case["Z"]) % 2,
            verbose=0,
        )
        block = np.array(case["curvature"])
        factor = nist.BOHR**2 / nist.HARTREE2EV
        result = harmonic_analysis(
            mol,
            np.array([[block, -block], [-block, block]]) * factor,
            mass=np.array(case["mass"]),
            imaginary_freq=False,
        )
        print(
            json.dumps(
                dict(
                    **info,
                    coordinate=-1,
                    delta_angstrom=0,
                    pyscf=pyscf.__version__,
                    hartree_bohr2_per_ev_angstrom2=factor,
                    frequency_cm=result["freq_wavenumber"].tolist(),
                    norm_mode=result["norm_mode"].tolist(),
                ),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--platform", default="Reference")
    parser.add_argument("--step-angstrom", type=float, default=0.001)
    args = parser.parse_args()
    for fixture in json.loads(args.input.read_text()):
        pin(fixture, mm.Platform.getPlatformByName(args.platform), args.step_angstrom)
