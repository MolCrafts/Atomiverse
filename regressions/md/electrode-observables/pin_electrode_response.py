"""Independent two-site Gaussian electrode reference in metal units."""

import json
import platform
from math import erf, fsum, hypot, pi, sqrt


def records():
    ke, e = 8.9875517923e9, 1.602176634e-19
    k = ke * e / 1e-10
    u, v, r = 1.0, 1.5, 4.0
    a, d = (k * sqrt(2 / pi) * eta for eta in (u, v))
    b = k * erf(r * u * v / hypot(u, v)) / r
    gap = hypot(a - d, 2 * b)
    for ion, every in ((False, 1), (True, 1), (True, 2)):
        trace = []
        for step in range(9):
            x = 1 + (step + 1) * 0.1
            phi = k * 0.5 * (erf(u * x) / x - erf(v * (r - x)) / (r - x)) if ion else 0
            q = (-1 - phi) / (a + d - 2 * b)
            if step % every == 0:
                trace.append(q)
            window = trace[-3:]
            n = len(window)
            mean = fsum(window) / n
            corr = [
                fsum(
                    (window[i] - mean) * (window[i + lag] - mean)
                    for i in range(n - lag)
                )
                / (n - lag)
                if lag < n
                else 0.0
                for lag in range(3)
            ]
            yield dict(
                reference="Scalfi 2020 two-site",
                python=platform.python_version(),
                ke=ke,
                e=e,
                eta=[u, v],
                psi=[0, 1],
                z=[18, 22],
                box=40,
                ion=ion,
                ion_q=0.5 if ion else 0,
                ion_z0=19,
                vz=1,
                dt=0.1,
                every=every,
                max_lag=2,
                step=step,
                accepted=list(range(0, step + 1, every)),
                window=window,
                q=q,
                cap=abs(q),
                variance=corr[0],
                corr=corr,
                condition=(a + d + gap) / (a + d - gap),
                proxy=max(a, d) / min(a, d),
            )


if __name__ == "__main__":
    for record in records():
        print(json.dumps(record))
