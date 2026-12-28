"""Generate Reference RPMD trajectories and separate ordinary bond pins."""

import json
import sys

import numpy as np
import openmm as mm


def positions(data, count):
    # Evaluate the specified Fourier polynomial on its own nodes. At full
    # even count the Nyquist sine vanishes and the cosine alternates.
    q = np.tile(data["q"], (count, 1, 1))
    phase = 2 * np.pi * np.arange(count)[:, None, None] / count
    for k in range(1, count // 2 + 1):
        q += (np.cos(k * phase) * data["cos"] + np.sin(k * phase) * data["sin"]) / k
    return q


def pin(data, p, m, groups):
    platform = mm.Platform.getPlatformByName("Reference")
    system = mm.System()
    for mass in data["mass"]:
        system.addParticle(mass)
    for index, name in enumerate(("fast", "slow")):
        if index in groups:
            bond = mm.HarmonicBondForce()
            bond.setForceGroup(index)
            bond.addBond(0, 1, data[name]["r0"], 2 * data[name]["K"])
            system.addForce(bond)

    def emit(**fields):
        print(
            json.dumps(
                dict(
                    version=mm.__version__,
                    platform=platform.getName(),
                    units="nm ps Da kJ/mol",
                    P=p,
                    M=m,
                    groups=groups,
                    **fields,
                ),
                allow_nan=False,
            )
        )

    q = positions(data, p)
    ordinary = mm.Context(system, mm.VerletIntegrator(data["dt_ps"]), platform)
    for group in groups:
        for a, point in enumerate(q if group == 0 else positions(data, m)):
            ordinary.setPositions(point)
            state = ordinary.getState(getForces=True, getEnergy=True, groups={group})
            emit(
                step=0,
                group=group,
                copy=a,
                q=point.tolist(),
                f=state.getForces(asNumpy=True)._value.tolist(),
                potential=state.getPotentialEnergy()._value,
            )
    del ordinary
    for factor in (1, 2, 4):
        rpm = mm.RPMDIntegrator(
            p,
            data["temperature_K"],
            1.0,
            data["dt_ps"] / factor,
            {1: m} if 1 in groups else {},
        )
        rpm.setApplyThermostat(False)
        ctx = mm.Context(system, rpm, platform)
        for b, point in enumerate(q):
            rpm.setPositions(b, point)
            rpm.setVelocities(b, np.asarray(data["v"]))
        last = 0
        for step in data["samples"]:
            if step > last:
                rpm.step((step - last) * factor)
            last = step
            states = [
                rpm.getState(b, getPositions=True, getVelocities=True) for b in range(p)
            ]
            emit(
                factor=factor,
                step=step,
                time_ps=step * data["dt_ps"],
                q=[s.getPositions(asNumpy=True)._value.tolist() for s in states],
                v=[s.getVelocities(asNumpy=True)._value.tolist() for s in states],
            )
        del ctx, rpm


if __name__ == "__main__":
    with open(sys.argv[1]) as stream:
        data = json.load(stream)
    for p, m in data["rings"]:
        pin(data, p, m, [0, 1])
    for groups in ([0], [1]):
        pin(data, 8, 3, groups)
