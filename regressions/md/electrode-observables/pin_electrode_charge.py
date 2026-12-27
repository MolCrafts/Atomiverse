"""Independent fixed-charge sums in elementary charges, one JSON line per step."""

import json
import math
import platform

types = [7, 2, 11, 7, 4, 9, 2, 1]
initial = [0.3, -0.6, 1.0, -0.1, 0.7, -0.8, 0.1, 0.4]
many = [9, 7, 13, 1, 2, 4]
for electrodes, charges in (
    ([7], initial),
    ([2, 7], initial),
    (many, initial),
    (many, [-0.4, 0.2, -1.0, 0.1, -0.9, 0.6, 0.3, -0.7]),
):
    totals = [
        math.fsum(q for t, q in zip(types, charges) if t == electrode)
        for electrode in electrodes
    ]
    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                units="e",
                types=types,
                charges=charges,
                electrodes=electrodes,
                totals=totals,
                prefix=(totals + [0.0] * 3)[:3],
            )
        )
    )
