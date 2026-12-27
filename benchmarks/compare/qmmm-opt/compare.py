"""Alternate capped water cluster gradients with PySCF and OpenMM CPU."""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto, scf
import pyscf
import openmm

root = Path(__file__).resolve().parents[3]
sys.path.extend(
    map(str, [root / "regressions/multiscale/qmmm", root / "tools/openmm_oracle"])
)
from compare_mechanical import AU, DECK, EV, HA, evaluate  # noqa: E402
from pin_qmmm_mechanical import cross_context  # noqa: E402

water = np.array(DECK["xyz_A"][:3])
cluster = np.vstack(
    [water + [3.4 * x, 3.4 * y, 0] for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]]
)
# The first water loses its second H. The MM partner follows all QM rows.
qm = np.delete(cluster, 2, axis=0)
n = len(qm)
g = 0.709
partner = qm[0] + (water[2] - qm[0]) / g
bath = np.array(
    [
        [x, y, z]
        for x in range(-6, 10, 3)
        for y in range(-6, 10, 3)
        for z in (-6, -3, 3, 6)
    ]
)
xyz = np.vstack([qm, partner, bath])
z = [8, 1] + [8, 1, 1] * 3 + [1] + [6] * len(bath)
deck = DECK | dict(
    atomic_number=z,
    types=[1, 2] + [1, 2, 2] * 3 + [2] + [3] * len(bath),
    charges_e=[-0.58, 0.27]
    + [-0.58, 0.27, 0.31] * 3
    + [0.31]
    + [0.02, -0.02] * (len(bath) // 2),
)
ctx = cross_context(deck, n, "CPU")
frames = []
for delta in [-0.015, 0, 0.015]:
    points = xyz.copy()
    points[0, 1] += delta
    frames.append(dict(xyz_A=points, qm_count=n, scale=g))
print(
    json.dumps(
        dict(
            load=os.getloadavg(),
            atoms=len(xyz),
            qm=n,
            threads=os.environ["OMP_NUM_THREADS"],
            openmm_threads=os.environ["OPENMM_CPU_THREADS"],
            pyscf=pyscf.__version__,
            openmm=openmm.version.full_version,
            platform="CPU",
            basis="STO-3G",
            conv_tol=1e-12,
            gradient_tol=1e-6,
            density_check=False,
            openmm_precision="CPU mixed",
            geometries=len(frames),
        )
    )
)
times = {"cpu": [], "oracle": []}
for _ in range(5):
    for backend in times:
        cycles = []
        totals = []
        start = perf_counter()
        for row in frames:
            if backend == "cpu":
                _, forces, energy, _, count = evaluate(row, True, True, deck, budget=0)
                cycles.append(count)
            else:
                r = row["xyz_A"]
                cap = (1 - g) * r[0] + g * r[n]
                mol = gto.M(
                    atom=list(zip(z[: n + 1], np.vstack([r[:n], cap]))),
                    basis="sto-3g",
                    verbose=0,
                )
                mf = scf.RHF(mol)
                mf.conv_tol = 1e-12
                mf.kernel()
                assert mf.converged
                qm_force = -mf.nuc_grad_method().kernel() * AU
                cycles.append(mf.cycles)
                ctx.setPositions(r / 10)
                state = ctx.getState(energy=True, forces=True)
                kj = openmm.unit.kilojoule_per_mole
                energy = (
                    mf.e_tot * HA + state.getPotentialEnergy().value_in_unit(kj) / EV
                )
                forces = state.getForces(asNumpy=True).value_in_unit(
                    kj / openmm.unit.nanometer
                ) / (10 * EV)
                forces[:n] += qm_force[:n]
                forces[0] += (1 - g) * qm_force[n]
                forces[n] += g * qm_force[n]
            totals.append((energy, float(np.max(abs(forces)))))
        times[backend].append(perf_counter() - start)
        print(
            json.dumps(
                dict(
                    backend=backend,
                    cycles=cycles,
                    energy_maxforce=totals,
                    seconds=times[backend][-1],
                )
            ),
            flush=True,
        )
print(
    json.dumps(dict(load=os.getloadavg(), best={k: min(v) for k, v in times.items()}))
)
