"""Run from the repository root with python -m benchmarks.compare.qmmm-mechanical-openmm.full."""

import argparse
import json
import os
from time import perf_counter

import numpy as np

from regressions.multiscale.qmmm.compare_mechanical import AU, DECK, EV, HA, evaluate
from tools.openmm_oracle.pin_qmmm_mechanical import observe

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--waters", type=int, default=8)
parser.add_argument("--runs", type=int, default=5)
args = parser.parse_args()
if not 1 <= args.waters <= 125:
    parser.error("choose 1 to 125 capped water units")

# A compact cluster with a single cut, surrounded by classical sites.
grid = np.indices((37, 37, 37)).reshape(3, -1).T - 18
centers = grid[np.argsort((grid**2).sum(axis=1), kind="stable")] * 3.1
# Break lattice reflection symmetries without changing the bulk density.
centers[1:] += np.random.default_rng(2026).uniform(-0.12, 0.12, centers[1:].shape)
water = np.array(DECK["xyz_A"][:3])
extra = (centers[1 : args.waters, None] + water).reshape(-1, 3)
solvent = centers[args.waters :]
xyz = np.vstack((water[:2], extra, water[2], solvent))
nq = 3 * args.waters - 1
deck = dict(DECK, xyz_A=xyz, qm_count=nq, cutoff_A=10.0)
for field, parent, pair in [
    ("atomic_number", 1, [6, 7]),
    ("charges_e", 0.31, [-0.25, 0.25]),
    ("types", 2, [3, 4]),
]:
    base = DECK[field][:3]
    deck[field] = (
        base[:2]
        + base * (args.waters - 1)
        + [parent]
        + np.resize(pair, len(solvent)).tolist()
    )

args.platform = "Reference"
args.conv_tol = 1e-12
print(
    json.dumps(
        dict(
            atoms=len(xyz),
            qm=nq,
            threads=os.getenv("OMP_NUM_THREADS"),
            energy_Ha=args.conv_tol,
            gradient=1e-6,
            density_test=False,
            load=os.getloadavg(),
        )
    )
)
for _ in range(args.runs):
    start = perf_counter()
    row, cycles = observe(deck, "cluster", 0.709, args)
    gradient = -np.asarray(row["gradient_Ha_Bohr"]) * AU
    target = np.zeros_like(xyz)
    target[:nq] = gradient[:-1]
    target[[0, nq]] += np.array([[1 - row["scale"]], [row["scale"]]]) * gradient[-1]
    energy = row["energy_Ha"] * HA
    for group in ("lj", "coul"):
        cross = np.asarray(row[group]["forces_kJ_mol_nm"]) / (10 * EV)
        target += cross
        e = row[group]["energy_kJ_mol"] / EV
        energy += e
    dr = np.asarray(row["xyz_A"]) - xyz[0]
    moment = dr.T @ target
    oracle = perf_counter() - start
    start = perf_counter()
    _, force, total, run, it, stress = evaluate(row, True, True, deck)
    cpu = perf_counter() - start
    bound = np.zeros_like(target)
    bound[:nq] = 1e-6 * AU
    bound[[0, nq]] += np.array([[1 - row["scale"]], [row["scale"]]]) * 1e-6 * AU
    limit = 1e-8 * HA
    for group in ("lj", "coul"):
        bound += abs(np.asarray(row[group]["forces_kJ_mol_nm"])) * (1e-8 / (10 * EV))
        limit += abs(row[group]["energy_kJ_mol"]) * (1e-8 / EV)
    voigt = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2])
    print(
        json.dumps(
            dict(
                cpu_s=cpu,
                driver_s=run,
                oracle_s=oracle,
                cpu_iterations=it,
                oracle_iterations=cycles,
                pyscf=row["pyscf"],
                openmm=row["openmm"],
                energy_error_eV=abs(total - energy),
                max_force_error=float(abs(force - target).max()),
                load=os.getloadavg(),
            )
        ),
        flush=True,
    )
    assert abs(total - energy) <= limit
    failed = np.argwhere(abs(force - target) > bound)
    assert not len(failed), failed[:5]
    assert np.all(abs(stress - moment[voigt]) <= (abs(dr).T @ bound)[voigt])
