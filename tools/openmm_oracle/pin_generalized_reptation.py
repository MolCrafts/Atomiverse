"""Periodic harmonic graph energies in eV for generalized reptation."""

import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm

from pin_umbrella import KJ_MOL_PER_EV


def context(deck, graph, platform):
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*np.eye(3) * (deck["box"] / 10))
    for _ in graph["xyz"]:
        system.addParticle(1)
    bonds = mm.HarmonicBondForce()
    angles = mm.HarmonicAngleForce()
    for group, force in enumerate((bonds, angles)):
        force.setUsesPeriodicBoundaryConditions(True)
        force.setForceGroup(group)
        system.addForce(force)
    for i, j in graph["bonds"]:
        bonds.addBond(int(i), int(j), deck["r0"] / 10, 200 * KJ_MOL_PER_EV * deck["kb"])
    for i, j, k in graph["angles"]:
        angles.addAngle(
            int(i), int(j), int(k), deck["theta0"], 2 * KJ_MOL_PER_EV * deck["ka"]
        )
    ctx = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform)
    )
    ctx.setPositions(np.asarray(graph["xyz"]) / 10)
    return ctx


def energies(deck, graph, platform):
    ctx = context(deck, graph, platform)
    return np.array(
        [
            ctx.getState(getEnergy=True, groups=mask).getPotentialEnergy()._value
            / KJ_MOL_PER_EV
            for mask in (1, 2, 3)
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--platform", default="Reference")
    args = parser.parse_args()
    deck = json.loads(args.input.read_text())
    for angular in (True, False):
        before, after = [
            energies(deck, g if angular else dict(g, angles=[]), args.platform)
            for g in (deck["before"], deck["after"])
        ]
        for reverse in (False, True):
            print(
                json.dumps(
                    dict(
                        version=mm.version.full_version,
                        revision=mm.version.git_revision,
                        platform=args.platform,
                        angular=angular,
                        reverse=reverse,
                        before=before.tolist(),
                        after=after.tolist(),
                        delta=(after - before).tolist(),
                    )
                )
            )
            before, after = after, before
