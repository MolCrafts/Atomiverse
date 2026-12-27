"""Run with repository root and regressions/mc/metropolis/nvt_transaction on PYTHONPATH."""

import json
import os
import sys
from math import exp
from time import perf_counter

import numpy as np
import openmm as mm
from nvt_python import chain
from openmm import unit
from replay import lattice

from tools.openmm_oracle.pin_cbmc import context

# libstdc++ replay from REFERENCE.md with row(0,50652), shift(-.08,.08).
draws = [
    (
        45786,
        -0.011548499353555508,
        -0.03302695226682846,
        0.030228984331744937,
        0.10500632922196933,
    ),
    (
        46051,
        0.062938579792672325,
        -0.060515124858818811,
        0.072736204551645603,
        0.94556359603924955,
    ),
    (
        47297,
        0.034440327585386579,
        -0.01428241072046238,
        0.05423897363050538,
        0.6523364689754414,
    ),
    (
        15464,
        0.013353717781208654,
        -0.059669490610650869,
        -0.071210499101684921,
        0.52399962402831901,
    ),
    (
        6346,
        0.045615716450405672,
        -0.037478323485941399,
        0.055387710350242245,
        0.85292042784217015,
    ),
    (
        17028,
        0.0044478539624740188,
        0.059329111489929989,
        -0.014873177893264783,
        0.01839449496996309,
    ),
    (
        31154,
        -0.068547236836739397,
        -0.0078179384974046556,
        0.0062666202563595313,
        0.23220075082070857,
    ),
    (
        49372,
        0.063876011639662958,
        0.030792028321081202,
        0.026007390137941844,
        0.074550289412936913,
    ),
]


def xyz(frame):
    return np.column_stack([frame["atoms"][key] for key in "xyz"])


def score(points):
    ctx.setPositions(points)
    return (
        ctx.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(unit.kilojoule_per_mole)
    )


threads = int(os.environ["OMP_NUM_THREADS"])
assert threads == int(os.environ["OPENMM_CPU_THREADS"])
n = 37**3
initial = xyz(lattice(n))
deck = dict(
    box=(n / 0.8) ** (1 / 3), positions=initial, bonds=[], epsilon=1, sigma=1, cutoff=3
)
ctx = context(deck, "CPU", shifted=True)
for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 5):
    load = os.getloadavg()
    frame = lattice(n)
    mc = chain(delta=0.08)
    mc.run(frame, 0)
    start = perf_counter()
    mc.run(frame, len(draws))
    cpu = perf_counter() - start
    points = initial.copy()
    energy = score(points)
    accepted = 0
    start = perf_counter()
    for row, x, y, z, u in draws:
        points[row] += (x, y, z)
        candidate = score(points)
        assert candidate > energy  # every proposal consumes a uniform
        if u < exp((energy - candidate) / 0.5):
            energy = candidate
            accepted += 1
        else:
            points[row] = initial[row]  # rows are distinct
    oracle = perf_counter() - start
    assert mc.accepts() == accepted and mc.attempts() == len(draws)
    np.testing.assert_allclose(xyz(frame), points, rtol=0, atol=1e-12)
    print(
        json.dumps(
            dict(
                openmm=mm.version.full_version,
                threads=threads,
                atoms=n,
                trials=len(draws),
                accepts=accepted,
                cpu=cpu,
                oracle=oracle,
                load=[load, os.getloadavg()],
            )
        ),
        flush=True,
    )
