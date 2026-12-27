"""Independent radial canonical quadrature for the harmonic H-REMD deck."""

import json
import math
import platform
import sys
from pathlib import Path


def accept_exact(a, b, beta, center):
    width = 9 * math.sqrt(1 / (min(a, b) * beta))
    lo = max(0, center - width)
    step = (center + width - lo) / 4000
    radii = [lo + i * step for i in range(4001)]
    u = [0.5 * (r - center) ** 2 for r in radii]

    def weights(k):
        return [r * r * math.exp(-beta * k * v) for r, v in zip(radii, u)]

    wa, wb = weights(a), weights(b)
    total = 0
    for x, w in zip(u, wa):
        if w < 1e-14:
            continue
        inner = 0
        for y, z in zip(u, wb):
            arg = -beta * (a - b) * (y - x)
            inner += z if arg >= 0 else z * math.exp(arg)
        total += w * inner
    return total / (sum(wa) * sum(wb))


if __name__ == "__main__":
    deck = json.loads(Path(sys.argv[1]).read_text())
    beta = deck["J_eV"] / (deck["kB_J_K"] * deck["temperature"])
    ladder = deck["lambdas"]
    edges = [
        accept_exact(a, b, beta, deck["center"]) for a, b in zip(ladder, ladder[1:])
    ]
    pairs = []
    i, j = map(str, deck["tags"])
    a, b = ladder[:2]
    for pair in deck["pairs"]:
        r = [abs(math.remainder(p[i] - p[j], deck["box"])) for p in pair]
        x, y = [0.5 * (d - deck["center"]) ** 2 for d in r]
        delta = (a - b) * (y - x)
        pairs.append(
            dict(
                delta=delta,
                probability=math.exp(min(0, -beta * delta)),
                accepted=[a * y, b * x],
                rejected=[a * x, b * y],
            )
        )
    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                deck=deck,
                edges=edges,
                mean=sum(edges) / len(edges),
                pairs=pairs,
            )
        )
    )
