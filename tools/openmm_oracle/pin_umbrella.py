"""OpenMM umbrella input deck. Output units are Å, rad, eV and eV/Å."""

import argparse
import json
import math

import openmm as mm
from openmm import unit

KJ_MOL_PER_EV = 96.48533212331002
CELL = [(8, 0, 0), (1, 9, 0), (-1, 2, 10)]
TAGS = [17, 4, 81, 39, 56]
SPRING = 2.5


def cases():
    asymmetric = [(0.3, 1.1, 0.5), (1, 0, 0), (4.2, 0.8, -0.2), (6, 1.8, 1)]
    yield "distance", asymmetric[:2], 0.7
    yield "angle", asymmetric[:3], 1.1
    yield "chain", asymmetric, 0.4
    axes = [(0, 1, 0), (0, 0, 0), (1, 0, 0)]
    yield "distance_center", axes[:2], 1
    yield "angle_center", axes, math.pi / 2
    yield "torsion_center", axes + [(1, 0, 1)], math.pi / 2
    yield "quarter", axes + [(1, 0, 1)], 0
    yield "negative", axes + [(1, 0, -1)], 0.3
    yield "planar", axes + [(1, 1, 0)], 0.7
    yield "endpoint", axes + [(1, -1, 0)], 0.7
    for sign in (-1, 1):
        yield f"branch_{sign}", axes + [(1, -1, sign * 0.0001)], -sign * 3.1
        yield f"near_zero_{sign}", axes + [(1, 1, sign * 0.0001)], 0.7

    # Dyadic coordinates with D = C - 3A/2. Both normals are tilted.
    c = (0.75, 1.5, -0.5)
    for index, center in ((31, 0.7), (10, -0.7)):
        a = (1.125 + index * 2**-30, 0.5, 1.25)
        d = tuple(x - 1.5 * y for x, y in zip(c, a))
        tilted = [a, (0, 0, 0), c]
        yield f"tilted_trans_{index}", tilted + [d], center
    for sign in (-1, 1):
        for power in (5, 12):
            endpoint = (d[0], d[1], d[2] + sign * 2**-power)
            yield f"tilted_branch_{sign}_{power}", tilted + [endpoint], sign * 3.1

    # Preserve all bits of D. Translating D before storage would round it.
    t = -5 * 2**-53
    points = [(1, 1, 0), (0, 0, 0), (2, 0, 2), (0.5 + t, -0.5 + t, 1)]
    yield "tilted_trans_subtraction", points, 0.5, 2.0, False


def pin(platform, name, points, center, spring=SPRING, translate=True):
    count = len(points)
    system = mm.System()
    for _ in TAGS:
        system.addParticle(1)
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*v) * unit.angstrom for v in CELL))
    coordinate = "r" if count == 2 else "theta"
    scale = 10 if count == 2 else 1
    for group, expression in enumerate((coordinate, f"0.5*k*({coordinate}-x0)^2")):
        if count == 2:
            force = mm.CustomBondForce(expression)
            force.addBond(0, 1)
        elif count == 3:
            force = mm.CustomAngleForce(expression)
            force.addAngle(0, 1, 2)
        else:
            force = mm.CustomTorsionForce(expression)
            force.addTorsion(0, 1, 2, 3)
        if group:
            force.addGlobalParameter("k", spring * KJ_MOL_PER_EV * scale**2)
            force.addGlobalParameter("x0", center / scale)
        force.setUsesPeriodicBoundaryConditions(True)
        force.setForceGroup(group)
        system.addForce(force)

    # Keep the unwrapped deck for virtual work. Move the last endpoint by
    # one lattice vector to exercise minimum imaging, including the tilt.
    unwrapped = points + [(3, 4, 5), (2, 3, 4), (6, 2, 3)][: 5 - count]
    positions = list(unwrapped)
    if translate:
        positions[count - 1] = [a - b for a, b in zip(points[-1], CELL[1])]
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    context.setPositions(positions * unit.angstrom)
    cv = context.getState(getEnergy=True, groups={0}).getPotentialEnergy()
    state = context.getState(getEnergy=True, getForces=True, groups={1})
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    forces = (
        state.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.angstrom
        )
        / KJ_MOL_PER_EV
    )
    # The tuple has zero torque. Use the lower triangle for xy,xz,yz
    # to avoid subtracting O(1) terms for near-planar yz in this deck.
    virial = [
        sum((r[i] - points[1][i]) * f[j] for r, f in zip(unwrapped, forces))
        for i, j in ((0, 0), (1, 1), (2, 2), (1, 0), (2, 0), (2, 1))
    ]
    return {
        "version": mm.version.full_version,
        "platform": platform.getName(),
        "name": name,
        "count": count,
        "k": spring,
        "center": center,
        "tags": TAGS,
        "cell": CELL,
        "positions": positions,
        "cv": cv.value_in_unit(unit.kilojoule_per_mole) * scale,
        "energy": energy / KJ_MOL_PER_EV,
        "forces": forces.tolist(),
        "virial": virial,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=["Reference"], default="Reference")
    parser.add_argument("--format", choices=["jsonl"], default="jsonl")
    args = parser.parse_args()
    for case in cases():
        print(
            json.dumps(
                pin(mm.Platform.getPlatformByName(args.platform), *case),
                allow_nan=False,
            )
        )
