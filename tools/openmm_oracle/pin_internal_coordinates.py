"""Pin a proper torsion chain and massless anchors on OpenMM Reference."""

import json
import math
import sys
from pathlib import Path

import openmm as mm
from openmm import unit

KJ = 96.48533212331002
platform = mm.Platform.getPlatformByName("Reference")


def record(context, case, stage):
    state = context.getState(positions=True, energy=True, forces=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    force = state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    )
    virial = (xyz - xyz[0]).T @ force / KJ
    result = {
        "case": case["case"],
        "stage": stage,
        "openmm": mm.version.full_version,
        "revision": mm.version.git_revision,
        "platform": platform.getName(),
        "xyz_nm": xyz.tolist(),
        "energy_kJ_mol": energy,
        "force_kJ_mol_nm": force.tolist(),
        "xyz_A": (10 * xyz).tolist(),
        "energy_eV": energy / KJ,
        "force_eV_A": (force / (10 * KJ)).tolist(),
        "virial_eV": virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]].tolist(),
    }
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    deck = json.loads(Path(sys.argv[1]).read_text())
    phase = deck["phase_rad"]

    for case in deck["cases"]:
        system = mm.System()
        phi = case.get("phi", phase - math.pi)
        bend = case.get("bend", 0)
        length = case.get("cd", 1)
        radius = length * math.cos(bend)
        points = [
            [0, case.get("ab", 1), 0],
            [0, 0, 0],
            [1, 0, 0],
            [
                1 + length * math.sin(bend),
                radius * math.cos(phi),
                radius * math.sin(phi),
            ],
        ]
        edges = [(0, 1), (1, 2), (2, 3)]
        if case.get("ac"):
            edges.append((0, 2))
        if case.get("duplicate"):
            edges.append((2, 3))
        if case.get("pair"):
            points.extend([[4, 0, 0], [5.3, 0, 0]])
            edges.append((4, 5))
        for i in range(len(points)):
            system.addParticle(0 if i < case["anchors"] else 12)
        bonds = mm.HarmonicBondForce()
        for i, j in edges:
            r = math.sqrt(2) if j - i == 2 else 1
            bonds.addBond(i, j, r / 10, 200 * deck["bond_K_eV_A2"] * KJ)
        angles = mm.HarmonicAngleForce()
        for i in range(2):
            angles.addAngle(
                i, i + 1, i + 2, math.pi / 2, 2 * deck["angle_K_eV_rad2"] * KJ
            )
        torsion = mm.PeriodicTorsionForce()
        torsion.addTorsion(0, 1, 2, 3, 1, phase, deck["torsion_K_eV"] * KJ)
        for term in (bonds, angles, torsion):
            system.addForce(term)
        context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
        context.setPositions(points * unit.angstrom)
        record(context, case, "initial")
        mm.LocalEnergyMinimizer.minimize(context, 1e-9, 1000)
        record(context, case, "minimum")
        del context
