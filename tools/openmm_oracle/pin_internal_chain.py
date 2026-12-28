"""OpenMM Reference pin for an anchored trans backbone in metal units."""

import json
import math
import sys
from pathlib import Path
from time import perf_counter

import openmm as mm
from pin_internal_coordinates import KJ, platform, record

deck = json.loads(Path(sys.argv[1]).read_text())
n = deck["sites"]
r = deck["length_A"]
theta = math.radians(deck["angle_deg"])
system = mm.System()
bonds = mm.HarmonicBondForce()
angles = mm.HarmonicAngleForce()
torsions = mm.PeriodicTorsionForce()
points = []
for i in range(n):
    fixed = i in (0, n - 1)
    system.addParticle(0 if fixed else 12)
    a = 0 if fixed else deck["distortion_A"]
    points.append(
        [
            i * r * math.sin(theta / 2) + a * math.sin(i),
            (i % 2) * r * math.cos(theta / 2) + a * math.cos(i),
            a * math.sin(2 * i),
        ]
    )
    if i >= 1:
        bonds.addBond(i - 1, i, r / 10, 200 * KJ * deck["bond_K_eV_A2"])
    if i >= 2:
        angles.addAngle(i - 2, i - 1, i, theta, 2 * KJ * deck["angle_K_eV_rad2"])
    if i >= 3:
        torsions.addTorsion(i - 3, i - 2, i - 1, i, 1, 0, KJ * deck["torsion_K_eV"])
for force in (bonds, angles, torsions):
    system.addForce(force)
context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
context.setPositions(points * mm.unit.angstrom)
case = {"case": "chain"}
record(context, case, "initial")
if "--count" in sys.argv:

    class Counter(mm.MinimizationReporter):
        iterations = 0

        def report(self, iteration, x, grad, args):
            self.iterations += 1
            return False

    counter = Counter()
    mm.LocalEnergyMinimizer.minimize(
        context, 10 * KJ * deck["tolerance_eV_A"], deck["limit"], counter
    )
    print(
        json.dumps(
            {"iterations": counter.iterations, "version": mm.version.full_version}
        ),
        file=sys.stderr,
    )
    sys.exit(0)
start = perf_counter()
mm.LocalEnergyMinimizer.minimize(
    context, 10 * KJ * deck["tolerance_eV_A"], deck["limit"]
)
elapsed = perf_counter() - start
record(context, case, "minimum")
print(
    json.dumps({"seconds": elapsed, "version": mm.version.full_version, "sites": n}),
    file=sys.stderr,
)
