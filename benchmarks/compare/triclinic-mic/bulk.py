"""Run with python bulk.py on one thread. The first paired evaluation warms both engines."""

import os
import time
import json

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ[
    "OPENMM_CPU_THREADS"
] = "1"
import molpy
import numpy as np
import openmm as mm
from atomiverse import Evaluate
from atomiverse.potentials.bond import Harmonic
from openmm import unit

print(mm.version.full_version, os.getloadavg(), flush=True)
n = 50000
rng = np.random.default_rng(123)
H = np.array([[96.0, 0, 0], [12, 96, 0], [6, 9, 96]])
a = rng.random((n // 2, 3))
d = rng.normal(size=a.shape)
d *= rng.uniform(1.9, 2.6, (len(a), 1)) / np.linalg.norm(d, axis=1)[:, None]
b = a + d @ np.linalg.inv(H)
wrapped = b % 1
xyz = np.stack([a, wrapped], axis=1).reshape(n, 3) @ H
xyz = (
    np.rint(xyz * 1048576 / 10) * 10 / 1048576
)  # exact same coordinates in nm and angstrom
print("crossing", np.sum((wrapped != b).any(axis=1)))
f = molpy.Frame()
f.meta["units_style"] = "metal"
f.box = molpy.Box.from_lengths_tilts(
    H.diagonal().tolist(), H[np.tril_indices(3, -1)].tolist()
)
atoms = molpy.Block()
for k, v in zip("xyz", xyz.T):
    atoms.insert(k, v.copy())
f["atoms"] = atoms
bonds = molpy.Block()
for j, k in enumerate(["atomi", "atomj"]):
    bonds.insert(k, np.arange(j, n, 2, dtype=np.uint32))
bonds.insert("type_id", np.zeros(n // 2, np.uint32))
f["bonds"] = bonds
ev = Evaluate(units="metal").set_evaluator(Harmonic([2.0], [2.5]))
s = mm.System()
s.setDefaultPeriodicBoxVectors(*(H * unit.angstrom))
bond = mm.HarmonicBondForce()
bond.setUsesPeriodicBoundaryConditions(True)
# OpenMM uses k/2 in kJ/mol/nm², Atomiverse uses K in eV/Å².
c = 96.48533212331002
for i in range(n):
    s.addParticle(12.0)
for i in range(0, n, 2):
    bond.addBond(i, i + 1, 0.25, 400 * c)
s.addForce(bond)
ctx = mm.Context(
    s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
)
ctx.setPositions(xyz * unit.angstrom)
best_cpu = best_reference = float("inf")
for rep in range(6):
    t = time.perf_counter()
    ev.run(f)
    e = f.meta["energy"]
    force = np.column_stack([f["atoms"]["f" + k] for k in "xyz"])
    cpu = time.perf_counter() - t
    t = time.perf_counter()
    ctx.setPositions(xyz * unit.angstrom)
    state = ctx.getState(getEnergy=True, getForces=True)
    ref = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) / c
    forces = state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    ) / (10 * c)
    oracle = time.perf_counter() - t
    if rep:
        best_cpu = min(best_cpu, cpu)
        best_reference = min(best_reference, oracle)
    print(
        json.dumps(
            dict(
                openmm=mm.version.full_version,
                n=n,
                bonds=n // 2,
                threads=1,
                evaluations=1,
                convergence=None,
                rep=rep,
                t_s=cpu,
                t_oracle_s=oracle,
                E=e,
                E_ref=ref,
                max_df=float(abs(forces - force).max()),
            )
        ),
        flush=True,
    )
    np.testing.assert_allclose(e, ref, rtol=1e-9, atol=0)
    np.testing.assert_allclose(force, forces, rtol=1e-9, atol=0)
print(os.getloadavg())
print(
    json.dumps(
        dict(
            n=n,
            openmm=mm.version.full_version,
            best_cpu_s=best_cpu,
            best_reference_s=best_reference,
        )
    )
)
