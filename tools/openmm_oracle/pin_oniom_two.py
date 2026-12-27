"""Record vacuum RHF and two independent shifted nonbonded observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm
import pyscf
from pyscf import gto, scf

KJ_MOL_PER_EV = 96.48533212331002
KE = 8.9875517923e9 * 1.602176634e-19 / 1e-10  # eV Å/e²


def low(deck, rows, platform, *, coulomb_modes=(False, True)):
    system = mm.System()
    pair = mm.CustomNonbondedForce(
        "4*sqrt(eps1*eps2)*(u*u-u-v*v+v)+k*q1*q2/r;"
        "u=(s/r)^6;v=(s/rc)^6;s=(sigma1+sigma2)/2"
    )
    rc = deck["cutoff_A"] / 10
    pair.addGlobalParameter("rc", rc)
    pair.addGlobalParameter("k", 0)
    for name in ("eps", "sigma", "q"):
        pair.addPerParticleParameter(name)
    pair.setNonbondedMethod(pair.CutoffNonPeriodic)
    pair.setCutoffDistance(rc)
    pair.setUseSwitchingFunction(False)
    pair.setUseLongRangeCorrection(False)
    diag = {i: (eps, sigma) for i, j, eps, sigma in deck["lj_eV_A"] if i == j}
    for i in rows:
        system.addParticle(1)
        eps, sigma = diag[deck["type_id"][i]]
        pair.addParticle([eps * KJ_MOL_PER_EV, sigma / 10, deck["charge_e"][i]])
    system.addForce(pair)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    ctx.setPositions(np.array(deck["xyz_A"])[rows] / 10)
    observations = []
    for charged in coulomb_modes:
        ctx.setParameter("k", KE * KJ_MOL_PER_EV / 10 if charged else 0)
        state = ctx.getState(getEnergy=True, getForces=True)
        observations.append(
            {
                "energy_kJ_mol": state.getPotentialEnergy().value_in_unit(
                    mm.unit.kilojoule_per_mole
                ),
                "forces_kJ_mol_nm": state.getForces(asNumpy=True)
                .value_in_unit_system(mm.unit.md_unit_system)
                .tolist(),
            }
        )
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck", type=Path)
    parser.add_argument("--platform", default="Reference")
    args = parser.parse_args()
    deck = json.loads(args.deck.read_text())
    rows = deck["model_rows"]
    mol = gto.M(
        atom=[(deck["atomic_number"][i], deck["xyz_A"][i]) for i in rows],
        basis=deck["basis"],
        unit="Angstrom",
        verbose=0,
    )
    rhf = scf.RHF(mol)
    rhf.conv_tol = deck["tol_Ha"]
    energy = rhf.kernel()
    if not rhf.converged:
        raise RuntimeError("RHF failed to converge")
    gradient = rhf.nuc_grad_method().kernel()
    platform = mm.Platform.getPlatformByName(args.platform)
    real = low(deck, list(range(len(deck["xyz_A"]))), platform)
    model = low(deck, rows, platform)
    for i, charged in enumerate((False, True)):
        print(
            json.dumps(
                dict(
                    deck=deck,
                    pyscf=pyscf.__version__,
                    openmm=mm.version.full_version,
                    platform=args.platform,
                    with_coulomb=charged,
                    ke_eV_A=KE,
                    energy_Ha=energy,
                    gradient_Ha_Bohr=gradient.tolist(),
                    low_real=real[i],
                    low_model=model[i],
                ),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
