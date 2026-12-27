"""Alternate warmed scores for bent 3- and 4-mers after an end transfer."""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import openmm as mm
from pin_generalized_reptation import KJ_MOL_PER_EV, context

threads = int(os.environ["OMP_NUM_THREADS"])
assert threads == int(os.environ["OPENMM_CPU_THREADS"])
runs = int(sys.argv[2])
deck = json.loads(
    Path("tools/openmm_oracle/inputs/generalized_reptation.json").read_text()
)
origins = np.indices((10, 20, 36)).reshape(3, -1).T * [4, 2, 1]
sites = np.array(
    [[0, 0, 0], [1, 0.3, 0], [2, 0, 0], [3, 0.2, 0], [0, 1, 0], [1, 1.2, 0], [2, 1, 0]]
)
xyz = (origins[:, None, :] + sites).reshape(-1, 3) + 0.3
deck["box"] = 41
offsets = np.arange(len(origins))[:, None, None] * 7
bonds = (offsets + [[0, 1], [1, 2], [2, 3], [4, 5], [5, 6]]).reshape(-1, 2)
angles = (offsets + [[0, 1, 2], [1, 2, 3], [4, 5, 6]]).reshape(-1, 3)
graph = dict(xyz=xyz, bonds=bonds, angles=angles)
start = perf_counter()
ctx = context(deck, graph, "CPU")
print(
    json.dumps(
        dict(
            version=mm.version.full_version,
            atoms=len(xyz),
            threads=threads,
            load=os.getloadavg(),
            openmm_setup=perf_counter() - start,
        )
    )
)
start = perf_counter()
with subprocess.Popen(
    [sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
) as proc:
    print(
        len(xyz),
        len(bonds),
        len(angles),
        deck["box"],
        deck["kb"],
        deck["r0"],
        deck["ka"],
        deck["theta0"],
        runs,
        file=proc.stdin,
    )
    for data in (xyz, bonds, angles):
        np.savetxt(proc.stdin, data, fmt="%.17g")
    proc.stdin.flush()
    for i in range(runs + 1):
        if i:
            print(1, file=proc.stdin, flush=True)
        line = next(line for line in proc.stdout if line.startswith("scores "))
        _, cpu, energy = line.split()
        if not i:
            print(
                json.dumps(
                    dict(cpu_setup_including_input_and_warmup=perf_counter() - start)
                )
            )
        start = perf_counter()
        e = sum(
            ctx.getState(getEnergy=True).getPotentialEnergy()._value for _ in range(20)
        )
        oracle = perf_counter() - start
        expected = e / (20 * KJ_MOL_PER_EV)
        print(
            json.dumps(
                dict(
                    run=i,
                    cpu=float(cpu),
                    oracle=oracle,
                    expected=expected,
                    energy=float(energy),
                    version=mm.version.full_version,
                )
            ),
            flush=True,
        )
        np.testing.assert_allclose(float(energy), expected, rtol=1e-9, atol=0)
    print(
        json.dumps(
            dict(
                mc_20=float(
                    next(
                        line for line in proc.stdout if line.startswith("chain ")
                    ).split()[1]
                ),
                load=os.getloadavg(),
            )
        )
    )
    assert proc.wait() == 0
