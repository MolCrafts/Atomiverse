"""Independent polynomial wells and OpenMM Verlet / L-BFGS reference."""

import json
import platform
from time import perf_counter

import openmm as mm

EV = 96.48533212331002
DT = 0.00002


class Iterations(mm.MinimizationReporter):
    def __init__(self):
        super().__init__()
        self.count = 0

    def report(self, iteration, x, grad, args):
        self.count += 1
        return False


def trajectory(r, sign, k, count=1, backend="Reference"):
    system = mm.System()
    bond = mm.CustomBondForce("ev*y^2*(18-32*y+15*y^2);y=10*r-1")
    bond.addGlobalParameter("ev", EV)
    system.addForce(bond)
    positions, velocities = [], []
    for i in range(count):
        for side in (-1, 1):
            system.addParticle(1)
            positions.append((side * r * 0.05, 0.4 * i, 0.4 * i))
            # At both stationary launches the initial half kick vanishes.
            velocities.append((sign * side * (EV * k) ** 0.5, 0, 0))
        bond.addBond(2 * i, 2 * i + 1, [])
    verlet = mm.VerletIntegrator(DT)
    ctx = mm.Context(system, verlet, mm.Platform.getPlatformByName(backend))
    ctx.setPositions(positions)
    reporter = Iterations()
    start = perf_counter()
    mm.LocalEnergyMinimizer.minimize(ctx, EV * 10e-9, 500, reporter)
    ctx.setVelocities(velocities)
    last = ctx.getState(energy=True).getPotentialEnergy()._value
    peak = None
    for step in range(1, 10001):
        verlet.step(1)
        state = ctx.getState(energy=True, positions=True)
        e = state.getPotentialEnergy()._value
        if peak is None and e < last:
            peak = [step - 1, last / EV / count]
        if peak and e > last:
            break
        previous = state
        last = e
    else:
        raise AssertionError("no valley")
    ctx.setPositions(previous.getPositions())
    mm.LocalEnergyMinimizer.minimize(ctx, EV * 10e-9, 500, reporter)
    result = ctx.getState(energy=True, positions=True, forces=True)
    elapsed = perf_counter() - start
    record = dict(
        openmm=mm.__version__,
        python=platform.python_version(),
        r=r,
        sign=sign,
        k=k,
        peak=peak,
        valley=[step - 1, last / EV / count],
        energy=result.getPotentialEnergy()._value / EV / count,
        x=[10 * v.x for v in result.getPositions()._value[:2]],
        iterations=reporter.count,
        atoms=2 * count,
    )
    if backend == "CPU":
        record["seconds"] = elapsed
    return record


if __name__ == "__main__":
    for r, sign, k, target, outcome in [
        (1, 1, 1.0, 1, "returned"),
        (1, 1, 1.8, 2, "rejected"),
        (1, 1, 1.8 / 1.1, 2, "accepted"),
        (2, -1, 1.8 / 1.1**2, 1, "revisited"),
    ]:
        row = trajectory(r, sign, k)
        y = target - 1
        expected = y * y * (18 - 32 * y + 15 * y * y)
        assert abs(row["energy"] - expected) <= (1e-9 if expected else 1e-12)
        assert (
            max(abs(a - b) for a, b in zip(row["x"], [-target / 2, target / 2])) <= 1e-7
        )
        print(json.dumps(dict(row, outcome=outcome)))
