"""Limmer et al., JCP 139, 184704 (2013), evaluated with rational moments."""

import json
import platform
from fractions import Fraction as F

metal = F("1.380649e-23") / F("1.602176634e-19")
archived = F("8.617333262e-5")
series = [F(2, 5), F(3, 5)] * 2
for order, voltage in (([1, 2], 1), ([2, 1], 1), ([1, 2], 0)):
    samples = []
    for n, left in enumerate([*series, series[-1]], 1):
        primary = left if order[0] == 1 else -left
        samples.append(primary)
        mean = sum(samples) / n
        variance = sum((q - mean) ** 2 for q in samples) / n
        print(
            json.dumps(
                dict(
                    oracle="Limmer JCP 139 184704 (2013)",
                    python=platform.python_version(),
                    order=order,
                    voltage=voltage,
                    n=n,
                    left=float(left),
                    totals=[float(primary), -float(primary)],
                    mean=float(mean),
                    variance=float(variance),
                    metal=float(variance / (300 * metal)),
                    archived=float(variance / (300 * archived)),
                    lj=float(variance / 300),
                    integral=float(mean / voltage) if voltage else None,
                )
            )
        )
