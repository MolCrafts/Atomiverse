"""Print Reference RPMD copy states in nm, ps, Da and kJ/mol."""

import json
import sys
import numpy as np
import openmm as mm


def context(data, factor, platform):
    system = mm.System()
    periodic = "box" in data
    if periodic:
        system.setDefaultPeriodicBoxVectors(*(np.eye(3) * data["box"]))
        force = mm.NonbondedForce()
        force.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        force.setCutoffDistance(data["cutoff"])
        force.setUseDispersionCorrection(False)
    else:
        force = mm.HarmonicBondForce()
    for i, m in enumerate(data["mass"]):
        system.addParticle(m)
        if periodic:
            force.addParticle(0.0, data["sigma"], data["epsilon"])
        elif i:
            force.addBond(i - 1, i, data["r0"], 2 * data["K"])
    system.addForce(force)
    integrator = mm.RPMDIntegrator(
        data["beads"], data["temperature_K"], 1.0, data["dt_ps"] / factor
    )
    integrator.setApplyThermostat(False)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform))
    for b in range(data["beads"]):
        integrator.setPositions(b, np.array(data["q"]) + b * np.array(data["dq"]))
        integrator.setVelocities(b, np.array(data["v"]) + b * np.array(data["dv"]))
    return ctx, integrator


if __name__ == "__main__":
    with open(sys.argv[1]) as stream:
        data = json.load(stream)
    calibration = dict(
        data,
        beads=2,
        mass=[1.0],
        q=[[0.0, 0.0, 0.0]],
        v=[[0.0, 0.0, 0.0]],
        dq=[[1.0, 0.0, 0.0]],
        dv=[[0.0, 0.0, 0.0]],
    )
    calibration.pop("box", None)
    ctx, integrator = context(calibration, 1, "Reference")
    energy = integrator.getTotalEnergy()._value
    print(mm.__version__, "two-copy energy", energy, "kJ/mol", file=sys.stderr)
    assert abs(np.sqrt(energy) / 2 - data["omega_per_bead_ps"]) < 1e-12
    del ctx, integrator
    cases = (
        [(p, 1) for p in data["rings"]]
        if "rings" in data
        else [(data["beads"], f) for f in (1, 2, 4)]
    )
    for beads, factor in cases:
        data["beads"] = beads
        ctx, integrator = context(data, factor, "Reference")
        last = 0
        for step in data["samples"]:
            if step > last:
                integrator.step((step - last) * factor)
            last = step
            states = [
                integrator.getState(
                    b,
                    getPositions=True,
                    getVelocities=True,
                    getForces=True,
                    getEnergy=True,
                )
                for b in range(data["beads"])
            ]
            kinetic = sum(s.getKineticEnergy()._value for s in states)
            potential = [s.getPotentialEnergy()._value for s in states]
            total = integrator.getTotalEnergy()._value
            print(
                json.dumps(
                    dict(
                        version=mm.version.full_version,
                        beads=beads,
                        dt=data["dt_ps"] / factor,
                        temperature=data["temperature_K"],
                        thermostat=False,
                        kinetic=kinetic,
                        spring=total - kinetic - sum(potential),
                        platform=ctx.getPlatform().getName(),
                        factor=factor,
                        step=step,
                        q=[
                            s.getPositions(asNumpy=True)._value.tolist() for s in states
                        ],
                        v=[
                            s.getVelocities(asNumpy=True)._value.tolist()
                            for s in states
                        ],
                        f=[s.getForces(asNumpy=True)._value.tolist() for s in states],
                        potential=potential,
                        H=total,
                    )
                )
            )
        del ctx, integrator
