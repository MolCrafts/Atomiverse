"""Alternate warm cross energy/force calls. Pass the atv_perf executable."""

import json
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
import openmm as mm
from openmm import unit

side = 37
n = side**3
i = np.arange(n)
grid = np.column_stack((i % side, i // side % side, i // side**2))
start = (side - 4) // 2
mask = ((grid >= start) & (grid < start + 4)).all(axis=1)
qm = np.flatnonzero(mask)
solvent = np.flatnonzero(~mask)
xyz = grid * 0.31
accepted = sum(
    int(np.count_nonzero(np.sum((xyz[solvent] - xyz[q]) ** 2, axis=1) < 1)) for q in qm
)
ev = 96.48533212331002
k = 8.9875517923e9 * 1.602176634e-19 / 1e-10 * ev / 10
system = mm.System()
force = mm.CustomNonbondedForce(
    f"4*sqrt(e1*e2)*(s*s-s-c*c+c)+{k}*q1*q2/r;"
    "s=(sigma/r)^6;c=(sigma/1.0)^6;sigma=(d1+d2)/2"
)
for key in ("e", "d", "q"):
    force.addPerParticleParameter(key)
for j in range(n):
    system.addParticle(1)
    force.addParticle([0.004 * ev, 0.28, 0.25] if j % 2 else [0.006 * ev, 0.30, -0.25])
force.addInteractionGroup(qm.tolist(), solvent.tolist())
force.setNonbondedMethod(force.CutoffNonPeriodic)
force.setCutoffDistance(1)
system.addForce(force)
ctx = mm.Context(
    system,
    mm.VerletIntegrator(0.001),
    mm.Platform.getPlatformByName("CPU"),
    {"Threads": "1"},
)
ctx.setPositions(xyz)
ctx.getState(energy=True, forces=True)
print(
    json.dumps(
        dict(
            atoms=n,
            qm=len(qm),
            accepted=accepted,
            threads=1,
            load=os.getloadavg(),
            cores=os.cpu_count(),
        )
    )
)
for _ in range(5):
    (result,) = json.loads(
        subprocess.check_output(
            [
                sys.argv[1],
                "run",
                "--case",
                "multiscale.qmmm-mechanical",
                "--threads",
                "1",
                "--repeats",
                "1",
                "--json",
                "-",
            ]
        )
    )
    start_time = perf_counter()
    state = ctx.getState(energy=True, forces=True)
    elapsed = perf_counter() - start_time
    print(
        json.dumps(
            dict(
                openmm=mm.version.full_version,
                atomiverse=result["build"]["git_sha"],
                t_s=result["samples"][0]["seconds"],
                t_oracle_s=elapsed,
                cpu_eV=result["metrics"]["energy"]["value"],
                oracle_eV=state.getPotentialEnergy().value_in_unit(
                    unit.kilojoule_per_mole
                )
                / ev,
            )
        ),
        flush=True,
    )
print(json.dumps(dict(load=os.getloadavg())))
