"""Warmed energy-only trial pools and separate public MC wall time.

Run at repository root with the root on PYTHONPATH and the compiled scores
client as argv[1] and terminal or bridge (default) as argv[2].
Set OMP_NUM_THREADS and OPENMM_CPU_THREADS to the same value.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import openmm as mm
from openmm import unit

from regressions.mc.cbmc.replay import frame_for, sampler
from tools.openmm_oracle.pin_cbmc import context

threads = int(os.environ["OMP_NUM_THREADS"])
assert threads == int(os.environ["OPENMM_CPU_THREADS"])
deck = json.loads(Path("tools/openmm_oracle/inputs/cbmc.json").read_text())
# Fill each 4 x 4 tile with a branched 16-mer. Use the same first seven
# backbone and branch sites as the small deck, with nine extra leaves/links.
tile = [(0, 1), (1, 1), (2, 1), (3, 1), (1, 2), (1, 3), (2, 0)]
edges = deck["bonds"].copy()
while len(tile) < 16:
    x, y = next(
        (x, y)
        for x in range(4)
        for y in range(4)
        if (x, y) not in tile and any(abs(x - a) + abs(y - b) == 1 for a, b in tile)
    )
    parent = next(i for i, (a, b) in enumerate(tile) if abs(x - a) + abs(y - b) == 1)
    edges.append((parent, len(tile)))
    tile.append((x, y))
spacing = 0.8 ** (-1 / 3)
origins = np.indices((9, 9, 36)).reshape(3, -1).T * [4, 4, 1]
sites = np.array([(x, y, 0) for x, y in tile])
xyz = ((origins[:, None, :] + sites).reshape(-1, 3) + 0.5) * spacing
bonds = (np.arange(len(origins))[:, None, None] * 16 + edges).reshape(-1, 2)
mode = sys.argv[2] if len(sys.argv) > 2 else "bridge"
case = deck["cases"][mode]
case["path"] = list(range(len(case["path"])))
deck.update(
    positions=xyz,
    bonds=bonds.tolist(),
    tags=list(range(len(xyz))),
    box=36 * spacing,
    r0=spacing,
    K=20.0,
    epsilon=1.0,
    sigma=1.0,
    bond_sigma=spacing / 2,
)
# Draw in bead-major order so each mode uses the same eight noise vectors
# at each step. Condition the bridge on site 3 before periodic wrapping.
points = (
    np.random.default_rng(deck["seed"]).standard_normal((2, 8, 3))
    .transpose(1, 0, 2)
)
prev = xyz[0]
for i in range(2):
    mean = prev
    sd = deck["bond_sigma"]
    if mode == "bridge":
        remaining = 3 - i
        mean = prev + (xyz[3] - prev) / remaining
        sd *= np.sqrt(1 - 1 / remaining)
    points[:, i] = mean + sd * points[:, i]
    prev = points[:, i]
points %= deck["box"]
ctx = context(deck, "CPU", False)
print(
    json.dumps(
        dict(
            mode=mode,
            n=len(xyz),
            threads=threads,
            load=os.getloadavg(),
            version=mm.version.full_version,
            scores=len(points),
            cutoff=deck["cutoff"],
            density=0.8,
        )
    )
)
with subprocess.Popen(
    [sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
) as proc:
    print(
        len(xyz),
        len(bonds),
        deck["box"],
        deck["K"],
        deck["r0"],
        deck["epsilon"],
        deck["sigma"],
        deck["cutoff"],
        file=proc.stdin,
    )
    np.savetxt(proc.stdin, xyz)
    np.savetxt(proc.stdin, bonds, fmt="%d")
    np.savetxt(proc.stdin, points.reshape(-1, 6))
    positions = xyz.copy()
    for iteration in range(6):
        if iteration:
            print(iteration, file=proc.stdin)
        proc.stdin.flush()
        line = next(line for line in proc.stdout if line.startswith("scores "))
        cpu, *energies = map(float, line.split()[1:])
        values = []
        start = perf_counter()
        for moving in points:
            positions[1:3] = moving
            ctx.setPositions(positions)
            values.append(
                ctx.getState(getEnergy=True)
                .getPotentialEnergy()
                .value_in_unit(unit.kilojoule_per_mole)
            )
        elapsed = perf_counter() - start
        error = max(abs(np.array(values) / energies - 1))
        if iteration:
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        candidates=len(points),
                        cpu=cpu,
                        oracle=elapsed,
                        openmm_cpu_relative_difference=error,
                        version=mm.version.full_version,
                    )
                )
            )
    assert proc.wait() == 0
print(json.dumps(dict(mode=mode, load_after=os.getloadavg())))
for i in range(5):
    frame = frame_for(deck, xyz)
    driver = sampler(deck, mode, False, 1.0)
    driver.run(frame, 0)
    start = perf_counter()
    driver.run(frame, 1)
    print(
        json.dumps(
            dict(
                mode=mode,
                public_mc_attempt_s=perf_counter() - start,
                attempts=driver.attempts(),
                accepts=driver.accepts(),
            )
        )
    )

# The vectorized CPU platform uses single precision for pair distances.
# Check the same full energies outside the timing loop in double precision.
reference = context(deck, "Reference", False)
for moving, energy in zip(points, energies):
    positions[1:3] = moving
    reference.setPositions(positions)
    expected = (
        reference.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(unit.kilojoule_per_mole)
    )
    print(
        json.dumps(
            dict(
                version=mm.version.full_version,
                mode=mode,
                platform="Reference",
                expected=expected,
                energy=energy,
            )
        )
    )
    np.testing.assert_allclose(energy, expected, rtol=1e-8, atol=0)
