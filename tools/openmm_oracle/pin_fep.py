"""OpenMM soft-core appearance windows. Inputs in Å, e and eV, outputs in eV."""

import argparse
import json

import openmm as mm
from openmm import unit

KJ_MOL_PER_EV = 96.48533212331002


def context(platform, positions, box, charges, power, epsilon, sigma, cutoff, alpha):
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(
        *(
            mm.Vec3(*axis) * box * unit.angstrom
            for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        )
    )
    # Only specify the energy. Lepton differentiates the complete expression.
    if charges is None:
        energy = "lambda*4*eps*(t^2-t-tc^2+tc);t=sig^6/S;tc=(sig/rc)^6"
    else:
        energy = "lambda*k*q1*q2*(S^(-1/6)-1/rc)"
    force = mm.CustomNonbondedForce(energy + f";S=r^6+{alpha}*sig^6*(1-lambda)^{power}")
    force.addGlobalParameter("lambda", 0)
    force.addEnergyParameterDerivative("lambda")
    force.addGlobalParameter("sig", sigma / 10)
    force.addGlobalParameter("rc", cutoff / 10)
    if charges is None:
        force.addGlobalParameter("eps", epsilon * KJ_MOL_PER_EV)
    else:
        force.addGlobalParameter("k", 14.399645478487878 * KJ_MOL_PER_EV / 10)
        force.addPerParticleParameter("q")
    for i in range(len(positions)):
        system.addParticle(1)
        force.addParticle([] if charges is None else [charges[i]])
    force.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    force.setCutoffDistance(cutoff * unit.angstrom)
    force.setUseSwitchingFunction(False)
    force.setUseLongRangeCorrection(False)
    system.addForce(force)
    ctx = mm.Context(
        system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform)
    )
    ctx.setPositions(positions * unit.angstrom)
    return ctx


def window(ctx, a, b):
    energies, slopes = [], []
    for coupling in (a, b):
        ctx.setParameter("lambda", coupling)
        state = ctx.getState(getEnergy=True, getParameterDerivatives=True)
        energies.append(
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            / KJ_MOL_PER_EV
        )
        slopes.append(state.getEnergyParameterDerivatives()["lambda"] / KJ_MOL_PER_EV)
    return [*energies, energies[1] - energies[0], *slopes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", default="Reference", choices=("Reference", "CPU"))
    parser.add_argument("--format", default="jsonl", choices=("jsonl",))
    args = parser.parse_args()
    for name, point, charges, power, endpoints in [
        ("dimer", [3, 0, 0], None, 1, [(0, 1)]),
        (
            "interior",
            [2.8, 1, 0.3],
            None,
            2,
            [(0.2, 0.7), (0.7, 0.2), (0.7, 1), (0.7, 0.7)],
        ),
        ("image", [47, 1, 1], None, 1, [(0.1, 0.8)]),
        ("cut", [8, 0, 0], None, 1, [(0, 1)]),
        ("outside", [8.1, 0, 0], None, 2, [(0.2, 0.9)]),
        ("opposite", [47, 1, 0], [1, -0.5], 1, [(0, 1)]),
        ("like", [3, 1, 2], [-1, -0.25], 2, [(0.2, 1)]),
        ("overlap-lj", [0, 0, 0], None, 1, [(0, 0.5)]),
        ("overlap-coul", [0, 0, 0], [1, -0.5], 1, [(0, 0.5)]),
    ]:
        params = dict(
            platform=args.platform,
            positions=[[0, 0, 0], point],
            box=50,
            charges=charges,
            power=power,
            epsilon=0.5,
            sigma=3,
            cutoff=8,
            alpha=0.5,
        )
        ctx = context(**params)
        for a, b in endpoints:
            print(
                json.dumps(
                    dict(
                        version=mm.version.full_version,
                        case=name,
                        **params,
                        a=a,
                        b=b,
                        values=window(ctx, a, b),
                    ),
                    allow_nan=False,
                )
            )


if __name__ == "__main__":
    main()
