"""Closed-form Gaussian electrodes in metal units, without image sums."""

import json
import platform
from math import dist, erf, hypot, pi, sqrt

eta = 2.0
k = 8.9875517923e9 * 1.602176634e-19 / 1e-10
a = k * eta * sqrt(2 / pi)


def h(r):
    return k * erf(eta * r / sqrt(2)) / r


# Electrode rows use B, A, A, B order, truncated to the case size.
s, z = 3.0, 5.0
sites = [(18, 20, 23), (18, 20, 18), (21, 20, 18), (21, 20, 23)]
for name, n in (("pair", 2), ("asymmetric", 3), ("aligned", 4), ("ion", 3)):
    qa, qb = -0.25, 0.4 if n == 4 else 0.25
    ion = (19, 20, 19) if name == "ion" else None
    matrix = [[a if i == j else h(dist(i, j)) for j in sites[:n]] for i in sites[:n]]
    trace = []
    for step in range(4 if ion else 1):
        b = [0.0] * n
        if ion:
            position = (*ion[:2], ion[2] + 0.1 * step)
            for i, site in enumerate(sites[:n]):
                r = dist(site, position)
                b[i] = k * 0.5 * erf(eta * r) / r
        c, d, f = h(s), h(z), h(hypot(s, z))
        if n == 2:
            q = [qb, qa]
            psi = [a * qa + d * qb, a * qb + d * qa]
        elif n == 3:
            x = qa / 2 - ((d - f) * qb + b[1] - b[2]) / (2 * (a - c))
            q = [qb, x, qa - x]
            psi = [
                a * x + c * (qa - x) + d * qb + b[1],
                a * qb + d * x + f * (qa - x) + b[0],
            ]
        else:
            q = [qb / 2, qa / 2, qa / 2, qb / 2]
            psi = [
                ((a + c) * qa + (d + f) * qb) / 2,
                ((a + c) * qb + (d + f) * qa) / 2,
            ]
        trace.append(dict(step=step, b=b, q=q, psi=psi, delta=psi[1] - psi[0]))
    print(
        json.dumps(
            dict(
                case=name,
                python=platform.python_version(),
                units="metal",
                eta=eta,
                k=k,
                sites=sites[:n],
                types=[2, 1, 1, 2][:n],
                targets=[qa, qb],
                matrix=matrix,
                ion=ion,
                ion_charge=0.5 if ion else 0,
                vz=1 if ion else 0,
                dt=0.1,
                box=40,
                trace=trace,
            ),
            allow_nan=False,
        )
    )
