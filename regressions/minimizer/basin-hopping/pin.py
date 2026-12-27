"""Evaluate the two stationary energies and Boltzmann factors analytically."""

import json
import platform
from decimal import Decimal as D, getcontext

getcontext().prec = 50
q = D(19) / 40
qc = D(152) / 3645
kb = D("1.380649e-23") / D("1.602176634e-19")
inner = D(57) / 200 + 4 * (q * q - q - qc * qc + qc)
outer = D(0)
temperature = (outer - inner) / (kb * D(2).ln())

if __name__ == "__main__":
    for t in (temperature, temperature / 2):
        print(
            json.dumps(
                dict(
                    python=platform.python_version(),
                    r_angstrom=[1, 2],
                    energy_eV=[inner, outer],
                    temperature_K=t,
                    uphill=((inner - outer) / (kb * t)).exp(),
                    downhill=1,
                    equal=1,
                ),
                default=str,
            )
        )
