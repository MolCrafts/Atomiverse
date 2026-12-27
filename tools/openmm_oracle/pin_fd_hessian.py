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


def strain_samples(system, platform, xyz, side):
    """Use axial strains, including along face diagonals in double cells."""
    n = len(xyz)
    force = system.getForce(system.getNumForces() - 1)
    doubled = mm.XmlSerializer.clone(system)
    pairs = doubled.getForce(doubled.getNumForces() - 1)
    for i in range(n):
        doubled.addParticle(system.getParticleMass(i))
        pairs.addParticle(*force.getParticleParameters(i))
    for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]:
        axes = np.eye(3)
        lengths = np.full(3, float(side))
        if i != j:
            axes[[i, j]] = np.array([[1, 1], [-1, 1]]) @ axes[[i, j]] / np.sqrt(2)
            lengths[[i, j]] *= np.sqrt(2)
        model = system if i == j else doubled
        model.setDefaultPeriodicBoxVectors(*np.diag(lengths / 10))
        context = mm.Context(model, mm.VerletIntegrator(0.001), platform)
        yield i, j, axes, lengths, context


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
    if "angle" in case:
        angles = mm.HarmonicAngleForce()
        angles.addAngle(*case["angle"], case["theta"], case["angle_k"] * kj_mol)
        system.addForce(angles)
    if "cutoff" in case:
        system.setDefaultPeriodicBoxVectors(*np.eye(3) * (case["side"] / 10))
        pairs = mm.NonbondedForce()
        pairs.setNonbondedMethod(pairs.CutoffPeriodic)
        pairs.setCutoffDistance(case["cutoff"] / 10)
        pairs.setUseDispersionCorrection(False)
        pairs.setUseSwitchingFunction(False)
        if "charge" in case:
            pairs.setNonbondedMethod(pairs.Ewald)
            pairs.setEwaldErrorTolerance(case["ewald_tol"])
        # SimTKOpenMMRealType.h and core/unit_constants.h, in eV Å/e².
        atv = 8.9875517923e9 * 1.602176634e-9
        omm = 1.602176634e-9 / (4 * np.pi * 8.8541878128e-12)
        for q in case.get("charge", np.zeros(len(case["Z"]))):
            pairs.addParticle(
                q * np.sqrt(atv / omm),
                case.get("sigma", 1) / 10,
                case.get("epsilon", 0) * kj_mol,
            )
        for i, j in case["edges"]:
            pairs.addException(i, j, 0, 1, 0)
        system.addForce(pairs)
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
    if "charge" in case:
        info.update(atv_coulomb=atv, openmm_coulomb=omm)
    strains = (
        list(strain_samples(system, platform, xyz, case["side"]))
        if "strain" in case
        else []
    )
    if "refinement" in case and case["refinement"] != [1, 2, 4]:
        raise ValueError("Richardson samples require h, h/2 and h/4")
    offsets = [
        sign * step / div for div in case.get("refinement", [1]) for sign in (1, -1)
    ]
    columns = []
    for c in range(-1, xyz.size):
        samples = []
        for delta in [0] if c == -1 else offsets:
            displaced = xyz.copy()
            displaced.flat[c] += delta
            context.setPositions(displaced / 10)
            state = context.getState(energy=True, forces=True)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            forces = state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            )
            samples.append(forces.ravel() / (10 * kj_mol))
            strain_ev = []
            if strains and abs(delta) in (0, step):
                for i, j, axes, lengths, ctx in strains:
                    coords = displaced
                    if i != j:
                        coords = np.vstack(
                            [coords, coords + np.eye(3)[i] * case["side"]]
                        )
                    for size in case["strain"]:
                        for sign in (1, -1):
                            scale = (1 + sign * size * np.eye(3)[i]) / 10
                            ctx.setPeriodicBoxVectors(*np.diag(lengths * scale))
                            ctx.setPositions((coords @ axes.T) * scale)
                            energy_q = ctx.getState(energy=True).getPotentialEnergy()
                            strain_ev.append(
                                energy_q.value_in_unit(unit.kilojoule_per_mole) / kj_mol
                            )
            print(
                json.dumps(
                    dict(
                        **info,
                        **({"strain_ev": strain_ev} if strain_ev else {}),
                        coordinate=c,
                        delta_angstrom=delta,
                        energy_ev=energy / kj_mol,
                        force_ev_angstrom=(forces / (10 * kj_mol)).tolist(),
                    ),
                    allow_nan=False,
                )
            )

        if c >= 0 and "refinement" in case:
            half = (samples[3] - samples[2]) / step
            quarter = (samples[5] - samples[4]) * 2 / step
            columns.append((4 * quarter - half) / 3)

    if "curvature" in case or columns:
        mol = pyscf.gto.M(
            atom=list(zip(case["Z"], xyz)),
            unit="Angstrom",
            spin=sum(case["Z"]) % 2,
            verbose=0,
        )
        if columns:
            n = len(xyz)
            matrix = np.column_stack(columns)
            curvature = (
                ((matrix + matrix.T) / 2).reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
            )
        else:
            block = np.array(case["curvature"])
            curvature = np.array([[block, -block], [-block, block]])
        factor = nist.BOHR**2 / nist.HARTREE2EV
        result = harmonic_analysis(
            mol,
            curvature * factor,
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
