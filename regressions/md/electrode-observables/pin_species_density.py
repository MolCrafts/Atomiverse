"""Exact planar number densities for two prescribed layer populations."""

import json
import platform
from fractions import Fraction

if __name__ == "__main__":
    total = [[Fraction(0)] * 4 for _ in range(2)]
    for sample, (lx, layers) in enumerate(
        [(10, [[2, 0, 1, 0], [0, 1, 0, 0]]), (20, [[1, 1, 1, 0], [0, 1, 0, 0]])],
        start=1,
    ):
        volume = lx * 10 * 2
        density = [[Fraction(n, volume) for n in row] for row in layers]
        for sums, row in zip(total, density):
            for i, value in enumerate(row):
                sums[i] += value
        print(
            json.dumps(
                {
                    "python": platform.python_version(),
                    "sample": sample,
                    "types": [7, 2],
                    "edges": [2, 4, 6, 8, 10],
                    "box": [lx, 10, 12],
                    "layers": layers,
                    "counts": list(map(sum, layers)),
                    "density": density,
                    "mean": [[value / sample for value in row] for row in total],
                },
                default=float,
            )
        )
