"""Compare every water–lattice cross force with raw OpenMM Reference forces."""

import json

import numpy as np
import openmm as mm
from openmm import unit

from compare_mechanical import DECK, EV, evaluate

grid = np.indices((32, 32, 32)).reshape(3, -1).T
xyz = np.vstack((DECK["xyz_A"][:3], (grid - 15.5) * 3.1)) / 10
n = len(xyz)
mm_rows = np.arange(3, n)
types = np.r_[DECK["types"][:3], 1 + mm_rows % 2]
charges = np.r_[DECK["charges_e"][:3], np.where(mm_rows % 2, 0.25, -0.25)]
deck = dict(
    atomic_number=np.r_[8, 1, 1, np.full(n - 3, 2)],
    types=types,
    charges_e=charges,
    lj_eV_A=[[1, 1, 0.006, 3.0], [2, 2, 0.004, 2.8]],
    cutoff_A=10.0,
)
row = dict(xyz_A=xyz * 10, qm_count=3, scale=None)
_, vacuum, *_ = evaluate(row, False, False, deck)
coupling, total, *_ = evaluate(row, True, True, deck)
cross = total - vacuum

# Keep Atomiverse in grid order. Give OpenMM complete reflection orbits
# so that it sums (x,-x,x,-x) and (y,y,-y,-y) consecutively on oxygen.
indices = mm_rows.reshape(32, 32, 32)
quartets = np.stack(
    [np.flip(indices, axes)[:16, :16] for axes in ((), 0, 1, (0, 1))], axis=-1
)
order = np.r_[0, 1, 2, quartets.ravel()]
np.testing.assert_array_equal(np.sort(order), np.arange(n))

system = mm.System()
k = 8.9875517923e9 * 1.602176634e-19 / 1e-10 * EV / 10
force = mm.CustomNonbondedForce(
    f"4*sqrt(e1*e2)*(s*s-s-c*c+c)+{k}*q1*q2/r;"
    "s=(sigma/r)^6;c=(sigma/1.0)^6;sigma=(d1+d2)/2"
)
for key in ("e", "d", "q"):
    force.addPerParticleParameter(key)
for i in order:
    system.addParticle(1)
    eps, sigma = (0.004, 0.28) if types[i] == 2 else (0.006, 0.30)
    force.addParticle([eps * EV, sigma, charges[i]])
force.addInteractionGroup([0, 1, 2], mm_rows.tolist())
force.setNonbondedMethod(force.CutoffNonPeriodic)
force.setCutoffDistance(1)
system.addForce(force)
ctx = mm.Context(
    system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
)
ctx.setPositions(xyz[order])
state = ctx.getState(energy=True, forces=True)
kj = unit.kilojoule_per_mole
energy = state.getPotentialEnergy().value_in_unit(kj) / EV
raw = state.getForces(asNumpy=True).value_in_unit(kj / unit.nanometer)
reference = raw[np.argsort(order)] / (10 * EV)
np.testing.assert_array_equal(reference[[0, 0, 1, 2], [0, 1, 0, 0]], 0)
np.testing.assert_allclose(cross, reference, rtol=1e-8, atol=0)
np.testing.assert_allclose(coupling.last_mm_energy(), energy, rtol=1e-8, atol=0)
nonzero = reference != 0
print(
    json.dumps(
        dict(
            openmm=mm.version.full_version,
            energy_eV=energy,
            qm_eV_A=reference[:3].tolist(),
            components=cross.size,
            max_relative_error=float(
                abs((cross - reference)[nonzero] / reference[nonzero]).max()
            ),
        )
    )
)
