"""Exact stationary values and midpoint projection for the quartic bond."""

import json
import platform
import sys
from fractions import Fraction
from pathlib import Path

deck = json.loads(Path(sys.argv[1]).read_text())
assert deck["bond"] == [1, 2, -2, 0, 1]


def energy(r):
    q = r - 2
    return q**4 - 2 * q**2


left, right = deck["projection"]
r = (Fraction(left[1]) + Fraction(right[1])) / 2
q = r - 2
slope = 4 * q * (q**2 - 1)
assert left[0] == right[0] == 0
assert deck["barrier"] == [[-0.5, 0.5], [-1.5, 1.5]]
print(json.dumps(dict(
    formula="quartic-v1", python=platform.python_version(), units=deck["units"],
    tags=deck["tags"], midpoint=[0, float(r)], energy=float(energy(r)),
    ordinary=[[float(slope), 0, 0], [0, 0, 0]],
    climbing=[[float(slope), 0, 0], [float(slope), 0, 0]],
    stationary_r=[1, 2, 3], stationary_energy=[energy(i) for i in (1, 2, 3)],
    barrier=energy(2) - energy(1),
)))
