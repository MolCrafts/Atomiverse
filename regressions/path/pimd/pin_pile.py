"""Local PILE conditional and equilibrium moments from finite-P harmonic pins."""

import json
import math
import platform
import sys
from pathlib import Path

deck = json.loads(Path(sys.argv[1]).read_text())
for line in sys.stdin:
    h = json.loads(line)
    p = h["p"]
    u = h["constants"]
    mass = h["mass"] * u["mvv2e"]
    theta = h["temperature"] * u["boltz"]
    tau = deck["tau"][h["units"]]
    for extra in [{}, *(e for e in deck["extra"] if e["p"] == p)]:
        dt = extra.get("dt", h["dt"])
        n = extra.get("atoms", 1)
        modes = []
        cov = 0
        for j in range(p):
            omega = 2 * math.sqrt(h["spring"] / mass) * math.sin(math.pi * j / p)
            k = h["trap"] + mass * omega**2
            w = math.sqrt(k / mass)
            gamma = 2 * omega if j else 1 / tau
            a = math.exp(-gamma * dt / 2)
            b = math.sqrt(theta / mass * -math.expm1(-gamma * dt))
            modes.append([a, b, a * deck["velocity"] + b * deck["noise"]])
            c, s = math.cos(w * dt), math.sin(w * dt)
            if j:
                cov += 6 * (theta / (p * k)) ** 2 * (c**2 - (a * s) ** 2) ** 2
            else:
                d = s / w if w else dt
                mean = [c * x + d * a * v for x, v in zip(h["x"], h["v"])]
                variance = (d * b) ** 2 / p
        case = {
            k: h[k]
            for k in (
                "p",
                "units",
                "temperature",
                "mass",
                "trap",
                "seed",
                "samples",
                "x",
                "v",
                "mean",
                "constants",
            )
        }
        case.update(extra)
        print(
            json.dumps(
                dict(
                    **case,
                    formula="local-PILE-v1",
                    doi="10.1063/1.3489925",
                    python=platform.python_version(),
                    inputs=deck,
                    interval=dt,
                    tau_centroid=tau,
                    modes=modes,
                    centroid=mean,
                    position_var=variance,
                    radius_var=h["variance"] / n,
                    covariance=cov / n,
                )
            )
        )
