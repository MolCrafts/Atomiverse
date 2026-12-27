"""Exact unnormalized closure volumes for a single reversible root."""

import itertools
import json
import math
import platform
from fractions import Fraction

H = Fraction(1, 8)
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def bonds(parallel, s):
    tail = [X, (0, 1, 1), Z, X] if parallel else [(1, 0, -s), Y, Z, X, Z]
    return [X, (0, 1, s), *tail]


def volume(parallel, s):
    axes = bonds(parallel, s)[1:]
    if parallel:
        columns = axes[:3]
    else:
        # Moment about bead 3, including the free terminal spin.
        zero = (0, 0, 0)
        moments = [(-s, s, -1), zero, zero, X, (0, 1, -1), (1, -1, 0)]
        columns = [a + m for a, m in zip(axes, moments, strict=True)]
    det = 0
    for p in itertools.permutations(range(len(columns))):
        inversions = sum(x > y for i, x in enumerate(p) for y in p[i + 1 :])
        det += (-1) ** inversions * math.prod(col[i] for col, i in zip(columns, p))
    return abs(det)


if __name__ == "__main__":
    for parallel in (False, True):
        plus, minus = (volume(parallel, s) for s in (H, -H))
        print(
            json.dumps(
                dict(
                    python=platform.python_version(),
                    parallel=parallel,
                    bonds=[bonds(parallel, s) for s in (H, -H)],
                    determinants=[plus, minus],
                    ratios=[plus / minus, minus / plus],
                    stationary=[minus / (plus + minus), plus / (plus + minus)],
                ),
                default=str,
            )
        )
