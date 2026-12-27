"""Alternate seeded terminal transfers and OpenMM scoring of each trial graph."""

import io
import itertools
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
deck["box"] = 20
chain = np.arange(8192).reshape(128, 64)
bonds = np.stack((chain[:, :-1], chain[:, 1:]), axis=-1).reshape(-1, 2)
angles = np.lib.stride_tricks.sliding_window_view(chain, 3, axis=1).reshape(-1, 3)
rng = np.random.default_rng(191)
steps = rng.normal(size=(128, 64, 3))
steps /= np.linalg.norm(steps, axis=2, keepdims=True)
steps[:, 0] = rng.uniform(0, deck["box"], (128, 3))
xyz = (steps.cumsum(axis=1) % deck["box"]).reshape(-1, 3)
data = io.StringIO()
print(
    len(xyz),
    len(bonds),
    len(angles),
    deck["box"],
    deck["kb"],
    deck["r0"],
    deck["ka"],
    deck["theta0"],
    file=data,
)
for rows in (xyz, bonds, angles):
    np.savetxt(data, rows, fmt="%.17g")
print(
    json.dumps(
        {
            "version": mm.version.full_version,
            "atoms": len(xyz),
            "threads": threads,
            "load": os.getloadavg(),
        }
    )
)
for i in range(runs + 1):
    output = subprocess.check_output(
        [sys.argv[1]], input=data.getvalue(), text=True
    ).splitlines()
    cpu = float(next(line.split()[1] for line in output if line.startswith("scores ")))
    trials = np.array(
        [line.split()[1:] for line in output if line.startswith("trial ")], dtype=float
    )
    assert trials.shape == (20, 6)
    if not i:
        prescribed = trials[:, :5]
        contexts = []
        chains = chain.tolist()
        for donor, recipient, x, y, z in prescribed:
            source = next(c for c in chains if donor in (c[0], c[-1]))
            target = next(c for c in chains if recipient in (c[0], c[-1]))
            assert source is not target
            source.remove(int(donor))
            target.insert(0 if target[0] == recipient else len(target), int(donor))
            xyz[int(donor)] = x, y, z
            graph = {
                "xyz": xyz,
                "bonds": [pair for c in chains for pair in itertools.pairwise(c)],
                "angles": [angle for c in chains for angle in zip(c, c[1:], c[2:])],
            }
            contexts.append(context(deck, graph, "CPU"))
    np.testing.assert_array_equal(trials[:, :5], prescribed)
    start = perf_counter()
    energies = [
        ctx.getState(getEnergy=True).getPotentialEnergy()._value for ctx in contexts
    ]
    oracle = perf_counter() - start
    expected = np.array(energies) / KJ_MOL_PER_EV
    np.testing.assert_allclose(trials[:, 5], expected, rtol=1e-9, atol=0)
    print(
        json.dumps(
            {
                "run": i,
                "cpu": cpu,
                "oracle": oracle,
                "version": mm.version.full_version,
                "max_error": float(max(abs(trials[:, 5] - expected))),
                "load": os.getloadavg(),
            }
        ),
        flush=True,
    )
