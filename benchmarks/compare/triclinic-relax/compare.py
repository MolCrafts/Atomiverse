"""Alternate one public cell step with two OpenMM CPU evaluations and affine work."""

import argparse
import json
import os
from time import perf_counter

import atomiverse
import molpy
import numpy as np
import openmm as mm
from atomiverse.minimizer import Minimize, StressConverged, TriclinicCellRelax
from atomiverse.potentials.bond import Harmonic
from openmm import unit

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--repeats",
    type=int,
    nargs=3,
    metavar=("NX", "NY", "NZ"),
    default=(25, 25, 20),
    help="positive repeat counts along the three lattice vectors (default: %(default)s)",
)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
args = parser.parse_args()
REPEATS = args.repeats
if min(REPEATS) < 1:
    parser.error("--repeats requires three positive integers")

THREADS = int(os.environ["OMP_NUM_THREADS"])
EV = 96.48533212331002
BAR = 1602176.634
PRIMITIVE = np.array([[5.5, 0.8, 0.4], [0.0, 5.6, 0.6], [0.0, 0.0, 6.4]])
H = PRIMITIVE * REPEATS
# One four-site chain per cell. Keep local, unwrapped lever arms for
# the molecular virial, but supply both engines wrapped positions.
sites = np.array(
    [[-0.14, 0.2, 0.1], [0.16, 0.1, 0.25], [0.35, -0.2, 0.45], [0.63, 0.05, 0.59]]
)
centres = np.indices(REPEATS).reshape(3, -1).T
xyz = ((centres[:, None, :] + sites).reshape(-1, 3) % REPEATS) @ PRIMITIVE.T
arms = sites @ PRIMITIVE.T
n = len(xyz)
i = np.arange(n, dtype=np.uint32).reshape(-1, 4)[:, :3].ravel()

before = os.getloadavg()
t = perf_counter()
initial = molpy.Frame()
initial.meta["units_style"] = "metal"
initial.box = molpy.Box.from_lengths_tilts(
    H.diagonal().tolist(), H[np.triu_indices(3, 1)].tolist()
)
atoms = molpy.Block()
for key, x in zip("xyz", xyz.T, strict=True):
    atoms.insert(key, x.copy())
atoms.insert("mass", np.full(n, 12.0))
atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
initial["atoms"] = atoms
edges = molpy.Block()
edges.insert("atomi", i)
edges.insert("atomj", i + 1)
edges.insert("type_id", np.zeros(len(i), np.uint32))
initial["bonds"] = edges
opt = Minimize(units="metal", device=args.device)
opt.set_evaluator(Harmonic([2.0], [2.5]))
opt.set_optimizer(TriclinicCellRelax(1.0, 0.05, BAR / 10))
opt.add_criterion(StressConverged(stol=1e-8))
opt.build()
setup = perf_counter() - t

t = perf_counter()
system = mm.System()
for _ in range(n):
    system.addParticle(12)
system.setDefaultPeriodicBoxVectors(*(H.T / 10))
bond = mm.HarmonicBondForce()
bond.setUsesPeriodicBoundaryConditions(True)
for a in i.tolist():
    bond.addBond(a, a + 1, 0.25, 400 * EV)
system.addForce(bond)
context = mm.Context(
    system,
    mm.VerletIntegrator(0.001),
    mm.Platform.getPlatformByName("CPU"),
    {"Threads": str(THREADS)},
)
setup_mm = perf_counter() - t


def evaluate(h, x):
    context.setPeriodicBoxVectors(*(h.T / 10))
    context.setPositions(x / 10)
    state = context.getState(getEnergy=True, getForces=True)
    return state.getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole
    ) / EV, state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    ) / (10 * EV)


def stress(offsets, forces):
    # Sum over identical unwrapped chain coordinates before contraction.
    return offsets.T @ forces.reshape(-1, 4, 3).sum(axis=0)


times = []
for trial in range(6):
    frame = initial.copy()
    t = perf_counter()
    result = opt.run(frame, 1)
    elapsed = perf_counter() - t
    t = perf_counter()
    _, forces = evaluate(H, xyz)
    w = stress(arms, forces)
    eps = 5 * (w + np.diag(w.diagonal())) / np.linalg.det(H)
    f = np.eye(3) + np.clip(eps, -0.05, 0.05)
    cell = f @ H
    q, r = np.linalg.qr(cell)
    q *= np.sign(np.diag(r))
    endpoint = xyz @ f.T
    energy, rotated = evaluate(np.triu(q.T @ cell), endpoint @ q)
    forces = rotated @ q.T
    final = stress(arms @ f.T, forces)
    converged = bool(np.max(abs(final.diagonal())) * BAR / np.linalg.det(cell) < 1e-8)
    oracle = perf_counter() - t
    assert result.iterations == 1 and result.converged == converged
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_allclose(frame.box.matrix, cell, rtol=1e-9, atol=0)
    np.testing.assert_allclose(frame.meta["energy"], energy, rtol=1e-9, atol=0)
    np.testing.assert_allclose(
        np.column_stack([atoms["f" + k] for k in "xyz"])[order],
        forces,
        rtol=1e-9,
        atol=0,
    )
    np.testing.assert_allclose(
        frame.meta["stress"],
        final[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
        rtol=1e-8,
        atol=0,
    )
    if trial:
        times.append((elapsed, oracle))
print(
    json.dumps(
        dict(
            atomiverse=atomiverse.__version__,
            openmm_cpu=mm.version.full_version,
            threads=THREADS,
            repeats=REPEATS,
            atoms=n,
            bonds=len(i),
            steps_each=1,
            evaluations_each=2,
            stol_bar_each=1e-8,
            converged_each=converged,
            device=args.device,
            setup_atomiverse_s=setup,
            setup_openmm_s=setup_mm,
            load_before=before,
            load_after=os.getloadavg(),
            pairs_s=times,
            t_s=min(x for x, y in times),
            t_oracle_s=min(y for x, y in times),
        )
    )
)
