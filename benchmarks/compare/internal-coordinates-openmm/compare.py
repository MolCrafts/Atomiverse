"""Alternate the native Wilson benchmark with OpenMM CPU on the same chains."""

import argparse
import json
import os
import subprocess
from time import perf_counter

import numpy as np
import openmm as mm


class Moves(mm.MinimizationReporter):
    """Count accepted iterations on an untimed warmup (callbacks copy 3N arrays)."""

    count = 0

    def report(self, iteration, x, grad, args):
        self.count += 1
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atv_perf")
    parser.add_argument("--side", type=int, default=23)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    side, steps, threads = args.side, args.steps, args.threads
    if side < 4 or steps < 1 or threads < 1:
        parser.error("Use side >= 4 and positive steps and threads")

    # Reduced units. One run length and energy map to 1 nm and 1 kJ/mol.
    setup = perf_counter()
    system = mm.System()
    bonds = mm.HarmonicBondForce()
    angles = mm.HarmonicAngleForce()
    torsions = mm.PeriodicTorsionForce()
    pairs = mm.CustomNonbondedForce("0.04*((1/r)^12-(1/r)^6-0.4^12+0.4^6)")
    pairs.setNonbondedMethod(pairs.CutoffPeriodic)
    pairs.setCutoffDistance(2.5)
    a = np.cbrt(4 / 0.8)
    system.setDefaultPeriodicBoxVectors(*np.diag([side * a] * 3))
    n = 4 * side**3
    i = np.arange(n)[:, None]
    d = np.arange(3)
    offset = np.where((i % 4 == 0) | (i % 4 == d + 1), 0.25, 0.75)
    x = a * ((i // 4 // side**d) % side + offset + 0.04 * np.sin(i * 1.7 + d))
    for j in range(n):
        system.addParticle(12)
        pairs.addParticle([])
        for k in range(j - j % 4, j):
            pairs.addExclusion(k, j)
        if j % 4:
            bonds.addBond(j - 1, j, 1.15, 10.0)
        if j % 4 >= 2:
            angles.addAngle(j - 2, j - 1, j, 1.2, 2.0)
        if j % 4 == 3:
            torsions.addTorsion(j - 3, j - 2, j - 1, j, 3, 0.0, 0.1)
    for force in (bonds, angles, torsions):
        force.setUsesPeriodicBoundaryConditions(True)
        system.addForce(force)
    system.addForce(pairs)
    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName("CPU"),
        {"Threads": str(threads)},
    )
    context.setPositions(x)
    initial = context.getState(energy=True, forces=True)
    energy = initial.getPotentialEnergy().value_in_unit(mm.unit.kilojoule_per_mole)
    force_norm = np.linalg.norm(
        initial.getForces(asNumpy=True).value_in_unit(
            mm.unit.kilojoule_per_mole / mm.unit.nanometer
        )
    )
    setup = perf_counter() - setup
    moves = Moves()
    mm.LocalEnergyMinimizer.minimize(context, 0.0, steps, moves)
    if moves.count != steps:
        raise RuntimeError(f"OpenMM completed {moves.count} of {steps} moves")

    command = [
        args.atv_perf,
        "run",
        "--case",
        "minimize.internal_coordinates.cpu",
        "--size",
        str(side),
        "--threads",
        str(threads),
        "--steps",
        str(steps),
        "--warmup",
        "1",
        "--repeats",
        "1",
        "--json",
        "-",
    ]
    print(
        json.dumps(
            {
                "openmm": mm.version.full_version,
                "atoms": n,
                "threads": threads,
                "steps": steps,
                "tolerance": 0,
                "initial_energy": energy,
                "initial_force_norm": force_norm,
                "oracle_setup_s": setup,
                "load_before": os.getloadavg(),
            }
        ),
        flush=True,
    )
    for rep in range(5):
        (result,) = json.loads(subprocess.check_output(command))
        metrics = {k: v["value"] for k, v in result["metrics"].items()}
        # The OpenMM CPU nonbonded kernel uses single precision.
        np.testing.assert_allclose(
            [metrics["initial_energy"], metrics["initial_force_norm"]],
            [energy, force_norm],
            rtol=1e-5,
        )
        context.setPositions(x)
        context.getState(energy=True)
        begin = perf_counter()
        mm.LocalEnergyMinimizer.minimize(context, 0.0, steps)
        elapsed = perf_counter() - begin
        final = (
            context.getState(energy=True)
            .getPotentialEnergy()
            .value_in_unit(mm.unit.kilojoule_per_mole)
        )
        if not final < energy:
            raise RuntimeError("OpenMM failed to decrease energy")
        print(
            json.dumps(
                dict(
                    rep=rep,
                    t_s=result["samples"][0]["seconds"],
                    t_oracle_s=elapsed,
                    oracle_energy=final,
                    **metrics,
                )
            ),
            flush=True,
        )
    print(json.dumps({"load_after": os.getloadavg()}))


if __name__ == "__main__":
    main()
