"""Müller and Brown, Theor. Chim. Acta 53, 75 (1979), dimensionless surface."""

import json
import math
import platform
import sys
from pathlib import Path


def surface(coefficients, x, y, z):
    energy = fx = fy = 0.0
    for amplitude, a, b, c, x0, y0 in coefficients:
        u, v = x - x0, y - y0
        g = amplitude * math.exp(a * u**2 + b * u * v + c * v**2)
        energy += g
        fx -= g * (2 * a * u + b * v)
        fy -= g * (b * u + 2 * c * v)
    return energy, (fx, fy, 0.0)


if __name__ == "__main__":
    deck = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            dict(
                formula="Muller-Brown-1979-v1",
                python=platform.python_version(),
                units="dimensionless",
                **deck,
                endpoint_energies=[
                    surface(deck["coefficients"], *p)[0] for p in deck["endpoints"]
                ],
            ),
            allow_nan=False,
        )
    )
