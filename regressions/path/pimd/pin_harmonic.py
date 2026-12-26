"""Finite-P harmonic closed forms derived in REFERENCE.md."""

import json
import math
import platform
import sys
from pathlib import Path

deck = json.loads(Path(sys.argv[1]).read_text())
cases = deck.pop("cases")
styles = deck.pop("units")
for case in cases:
    p = case["p"]
    u = styles[case["units"]]
    mass = case["mass"] * u["mvv2e"]
    kt = u["boltz"] * case["temperature"]
    spring = mass * p * (math.tau * kt / u["h"]) ** 2
    a = [case["trap"] + 4 * spring * math.sin(math.pi * j / p) ** 2 for j in range(p)]
    mean = 3 * kt / p * sum(1 / k for k in a[1:])
    variance = 6 * (kt / p) ** 2 * sum(1 / k**2 for k in a[1:])
    width = 5 * math.sqrt(variance / deck["samples"])
    t = 6 * case["dt"]
    transfer = []
    for k in a:
        w = math.sqrt(k / mass)
        transfer.append(
            [math.cos(w * t), math.sin(w * t) / w if w else t, -w * math.sin(w * t)]
        )
    c, b, _ = transfer[0]
    centroid = [c * x + b * v for x, v in zip(deck["x"], deck["v"])]
    # Zero-mean x perturbation localized at bead zero minus its average.
    # Its nonconstant complex Fourier amplitudes are all equal.
    positions, velocities = [], []
    for s in range(p):
        x, v = deck["x"][0], deck["v"][0]
        pos, vel = centroid[0], transfer[0][2] * x + c * v
        for j, (cosine, drift, kick) in enumerate(transfer[1:], 1):
            weight = math.cos(math.tau * j * s / p) / p
            pos += weight * (cosine * deck["displacement"] + drift * deck["impulse"])
            vel += weight * (kick * deck["displacement"] + cosine * deck["impulse"])
        positions.append(pos)
        velocities.append(vel)
    print(
        json.dumps(
            dict(
                formula="finite-P-v1",
                python=platform.python_version(),
                **deck,
                **case,
                constants=u,
                spring=spring,
                time=t,
                transfer=transfer,
                centroid=centroid,
                bead_x=positions,
                bead_vx=velocities,
                mean=mean,
                variance=variance,
                bounds=[mean - width, mean + width],
            )
        )
    )
