"""Print independent vacuum and classical cross observations for capped water."""

import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit
import pyscf
from pyscf import gto, scf


def cross_context(deck, nq, platform):
    n = len(deck["types"])
    system = mm.System()
    for _ in range(n):
        system.addParticle(1)
    # Lepton mixes diagonals except for the explicit 1–3 override.
    ev = 96.48533212331002
    *diags, (a, b, eps, sig) = deck["lj_eV_A"]
    params = {i: (e * ev, s / 10) for i, _, e, s in diags}
    rc = deck["cutoff_A"] / 10
    k = 8.9875517923e9 * 1.602176634e-19 / 1e-10 * ev / 10
    expressions = {
        "lj": f"4*e*(s*s-s-c*c+c);s=(d/r)^6;c=(d/{rc})^6;"
        f"e=select(o,{eps * ev},sqrt(eps1*eps2));d=select(o,{sig / 10},(sig1+sig2)/2);"
        f"o=delta(t1-{a})*delta(t2-{b})+delta(t2-{a})*delta(t1-{b})",
        "coul": f"{k}*q1*q2/r",
    }
    for group, expr in enumerate(expressions.values()):
        force = mm.CustomNonbondedForce(expr)
        for key in ("t", "eps", "sig", "q"):
            force.addPerParticleParameter(key)
        for t, q in zip(deck["types"], deck["charges_e"]):
            force.addParticle([t, *params.get(t, (0, 0)), q])
        force.addInteractionGroup(set(range(nq)), set(range(nq, n)))
        force.setNonbondedMethod(force.CutoffNonPeriodic)
        force.setCutoffDistance(rc)
        force.setForceGroup(group)
        system.addForce(force)
    return mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform)
    )


def observe(deck, name, scale, args):
    xyz = np.array(deck["xyz_A"], float)
    nq = 3 if scale is None else 2
    capped = xyz[:3].copy()
    if scale is not None:
        if "snapshots" not in deck:
            xyz[2] = xyz[0] + (xyz[2] - xyz[0]) / 0.709
        capped[2] = (1 - scale) * xyz[0] + scale * xyz[2]
    mol = gto.M(
        atom=list(zip("OHH", capped)), unit="Angstrom", basis="sto-3g", verbose=0
    )
    mf = scf.RHF(mol)
    mf.conv_tol = args.conv_tol
    mf.kernel()
    assert mf.converged
    row = dict(
        case=name,
        conv_tol=args.conv_tol,
        cycles=mf.cycles,
        xyz_A=xyz.tolist(),
        qm_count=nq,
        scale=scale,
        pyscf=pyscf.__version__,
        energy_Ha=mf.e_tot,
        gradient_Ha_Bohr=mf.nuc_grad_method().kernel().tolist(),
        openmm=mm.version.full_version,
        platform=args.platform,
    )
    ctx = cross_context(deck, nq, args.platform)
    ctx.setPositions(xyz / 10)
    kj = unit.kilojoule_per_mole
    for group, key in enumerate(("lj", "coul")):
        state = ctx.getState(energy=True, forces=True, groups={group})
        row[key] = dict(
            energy_kJ_mol=state.getPotentialEnergy().value_in_unit(kj),
            forces_kJ_mol_nm=state.getForces(asNumpy=True)
            .value_in_unit(kj / unit.nanometer)
            .tolist(),
        )
    print(json.dumps(row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--platform", default="Reference")
    parser.add_argument("--conv-tol", type=float, default=1e-12)
    args = parser.parse_args()
    deck = json.loads(args.input.read_text())
    for snapshot in deck.get("snapshots", []):
        observe(deck | snapshot, snapshot["case"], snapshot["scale"], args)
    for name, scale in deck.get("cases", {}).items():
        observe(deck, name, scale, args)
