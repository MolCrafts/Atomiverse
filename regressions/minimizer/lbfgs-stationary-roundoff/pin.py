"""Exact inner minimum of the shifted Lennard-Jones plus harmonic dimer."""

import json
import platform
from decimal import Decimal, localcontext
from fractions import Fraction

k = Fraction(57, 200)
x = Fraction(19, 40)
xc = x / Fraction(3, 2) ** 6
energy = k + 4 * (x**2 - x - xc**2 + xc)
slope = -2 * k + 24 * x * (1 - 2 * x)
curvature = 2 * k + 24 * x * (26 * x - 7)

if __name__ == "__main__":
    assert slope == 0 and curvature == Fraction(1539, 25)
    with localcontext() as ctx:
        ctx.prec = 50
        print(
            json.dumps(
                {
                    "python": platform.python_version(),
                    "energy_eV": str(Decimal(energy.numerator) / energy.denominator),
                    "slope_eV_A": float(slope),
                    "curvature_eV_A2": float(curvature),
                }
            )
        )
