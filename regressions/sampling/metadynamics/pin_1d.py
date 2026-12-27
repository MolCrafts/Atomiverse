"""Finite analytic distance-bias decks. Energies in eV, lengths in angstrom."""

import json
from decimal import Decimal as D
from decimal import getcontext

getcontext().prec = 60
a = D("0.1")
sigma = D("0.2")
kB = D("1.380649e-23") / D("1.602176634e-19")
q = D("-0.125").exp()
r = D("-0.5").exp()
zero = D(0)

for gamma in (1, 10):
    thermal = (gamma - 1) * kB * 300
    b = a if gamma == 1 else a * (-a * q / thermal).exp()
    c = a if gamma == 1 else a * (-(a + b * q) / thermal).exp()
    # Distance, count, height, bias, radial force on atom 2.
    moving = [
        ("2.0", 0, zero, zero, zero),
        ("2.0", 0, zero, zero, zero),
        ("2.0", 1, a, a, zero),
        ("2.1", 1, zero, a * q, D("2.5") * a * q),
        ("2.1", 2, b, a * q + b, D("2.5") * a * q),
        ("2.0", 2, zero, a + b * q, -D("2.5") * b * q),
        ("2.0", 3, c, a + b * q + c, -D("2.5") * b * q),
        ("2.2", 3, zero, (a + c) * r + b * q, 5 * (a + c) * r + D("2.5") * b * q),
    ]
    second = a if gamma == 1 else a * (-a / thermal).exp()
    fixed = [
        ("2.0", 0, zero, zero, zero),
        ("2.0", 1, a, a, zero),
        ("2.0", 2, second, a + second, zero),
    ]
    for deck, pace, samples in (("moving", 2, moving), ("fixed", 1, fixed)):
        for j, (s, count, height, bias, radial) in enumerate(samples, 1):
            # Tilt the final moving sample along (3, 4, 0) / 5.
            direction = (3, 4, 0) if s == "2.2" else (5, 0, 0)
            f2 = [radial * i / 5 for i in direction]
            print(
                json.dumps(
                    {
                        "deck": deck,
                        "gamma": gamma,
                        "pace": pace,
                        "h0": a,
                        "sigma": sigma,
                        "temperature": 300,
                        "j": j,
                        "s": s,
                        "displacement": [D(s) * i / 5 for i in direction],
                        "count": count,
                        "height": height,
                        "bias": bias,
                        "forces": [[-x for x in f2], f2],
                    },
                    default=str,
                )
            )
