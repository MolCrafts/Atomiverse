"""OpenMM REST2 deck. Input in metal units, output in eV and eV/angstrom."""

import numpy as np
import openmm as mm

EV = 96.48533212331002


def context(data, mask, bonds, platform, threads=1):
    system = mm.System()
    L = data["box"] / 10
    system.setDefaultPeriodicBoxVectors(*np.eye(3) * L)
    pair = mm.CustomNonbondedForce(
        "a1*a2*(4*eps*((sig/r)^12-(sig/r)^6)+c*q1*q2/r);"
        "a1=1+(sqrt(lam)-1)*s1;a2=1+(sqrt(lam)-1)*s2"
    )
    pair.addGlobalParameter("eps", data["epsilon"] * EV)
    pair.addGlobalParameter("sig", data["sigma"] / 10)
    pair.addGlobalParameter("c", data["coulomb"] * EV / 10)
    pair.addPerParticleParameter("s")
    pair.addPerParticleParameter("q")
    pair.setNonbondedMethod(pair.CutoffPeriodic)
    pair.setCutoffDistance(data["cutoff"] / 10)
    pair.setUseLongRangeCorrection(False)
    for i, s in enumerate(mask):
        system.addParticle(20.0)
        pair.addParticle([s, data["charges"][i]])
    bond = mm.CustomBondForce(
        "0.5*k*(r-r0)^2*(1+(sqrt(lam)-1)*si)*(1+(sqrt(lam)-1)*sj)"
    )
    for key in ("si", "sj", "k", "r0"):
        bond.addPerBondParameter(key)
    bond.setUsesPeriodicBoundaryConditions(True)
    for i, j in bonds:
        pair.addExclusion(int(i), int(j))
        bond.addBond(
            int(i),
            int(j),
            [mask[i], mask[j], data["spring"] * EV * 100, data["length"] / 10],
        )
    for group, force in enumerate((pair, bond)):
        force.addGlobalParameter("lam", 1.0)
        force.setForceGroup(group)
        system.addForce(force)
    props = {"Threads": str(threads)} if platform == "CPU" else {}
    return mm.Context(
        system,
        mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName(platform),
        props,
    )


def measure(ctx, l, groups=3):
    ctx.setParameter("lam", float(l))
    state = ctx.getState(energy=True, forces=True, groups=groups)
    return state.getPotentialEnergy()._value / EV, state.getForces(
        asNumpy=True
    )._value / (10 * EV)
