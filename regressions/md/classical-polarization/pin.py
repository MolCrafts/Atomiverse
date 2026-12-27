"""Exact charge moments for ballistic motion, independent of the MD engine."""

import json
import sys
from fractions import Fraction

print(sys.version)
for step in range(3):
    moment = (Fraction(25, 2) + step, Fraction(-27, 2) - step, Fraction(37, 2) + step)
    print(
        json.dumps(
            {
                "step": step,
                "dipole": list(map(str, moment)),
                "polarization": [str(x / 960) for x in moment],
            }
        )
    )
print(
    json.dumps(
        {
            "case": "cubic",
            "dipole": ["0", "0", "4"],
            "polarization": ["0", "0", str(Fraction(4, 20**3))],
        }
    )
)
for step in range(3):
    moment = [Fraction((23 + 2 * step) * d, 16) for d in (5, -8, 12)]
    print(
        json.dumps(
            {
                "case": "tilted",
                "step": step,
                "dipole": list(map(str, moment)),
                "polarization": [str(x / 960) for x in moment],
            }
        )
    )
