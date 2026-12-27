"""Exact enumeration of the metal-unit exchange deck, without a sampler."""

import json
import platform
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from math import log, sqrt

sites = [(1, 1, 1), (2, 1, 1), (2, 2, 1)]
pairs = list(combinations(range(3), 2))
# Only tag 1 carries charge. With Ex = -1, energy in eV is its x in Angstrom.
counts = Counter()
moves = Counter()
for state in permutations(sites):
    energy = state[0][0]
    counts[energy] += 1
    for i, j in pairs:
        trial = list(state)
        trial[i], trial[j] = trial[j], trial[i]
        moves[energy, trial[0][0]] += 1

proposal = [
    [Fraction(moves[i, j], counts[i] * len(pairs)) for j in sorted(counts)]
    for i in sorted(counts)
]
up = proposal[0][1] * Fraction(counts[1], counts[2])
down = proposal[1][0]
print(
    json.dumps(
        dict(
            python=platform.python_version(),
            source="10.1103/PhysRevLett.86.2050",
            sites=sites,
            charges=[1, 0, 0],
            field=[-1, 0, 0],
            pairs=[(i + 1, j + 1) for i, j in pairs],
            counts=counts,
            dos=[Fraction(counts[i], counts.total()) for i in sorted(counts)],
            gap=log(counts[2] / counts[1]),
            proposal=proposal,
            transition=[[1 - up, up], [down, 1 - down]],
            window=[0.5, 2.5],
            edges=[1, 2, 3],
            excluded=[0, 1, 2],
            rejected=dict(histogram=[1, 0], log_dos=[1, 0]),
            same_bin=dict(histogram=[0, 1], log_dos=[0, 1]),
            refined=dict(histogram=[0, 0], log_dos=[1, 1], gamma=0.5),
            tolerance=1e-12,
            successes=48,
            gap_error=0.05,
            chains=10000,
            frequency_error=sqrt(log(2000) / 20000),
        ),
        default=str,
    )
)
