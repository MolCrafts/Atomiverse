"""Exact prescribed charges and centered covariances, in metal units."""

import json
from fractions import Fraction as F

from pin_electrode_response import records

kbt = 300 * F("1.380649e-23") / F("1.602176634e-19")


def pin(order, series, every, window=None):
    rows = [[q, -q, 2 * q, F(1, 8)] for q in series]
    steps = list(range(0, len(rows), every))
    expected = [[rows[i][g - 1] if g <= 4 else 0 for g in order] for i in steps]
    retained = expected[-window:] if window else expected
    n = len(retained)
    channels = []
    for values in zip(*retained):
        mean = sum(values, F()) / n
        d = [q - mean for q in values]
        channels.append(
            [sum(x * y for x, y in zip(d, d[k:])) / (n - k) for k in range(n)]
        )
    return dict(
        types=[1, 2, 3, 4],
        electrodes=order,
        inputs=rows,
        steps=steps,
        every=every,
        totals=expected,
        corr=list(zip(*channels)),
        capacitance=[c[0] / kbt for c in channels],
    )


if __name__ == "__main__":
    plate = [F(2, 5), F(3, 5)] * 2
    for order in ([1, 2, 3, 4, 9], [9, 4, 3, 2, 1]):
        for seq in (plate, plate + plate[-1:]):
            print(json.dumps(pin(order, seq, 1), default=float))
    print(json.dumps(pin([2, 1], [plate[0]] * 9, 2), default=float))
    moving = [r for r in records() if r["ion"] and r["every"] == 2]
    response = pin([1, 2], [r["q"] for r in moving], 2, window=3)
    response["corr"] = [[c, c] for c in moving[-1]["corr"]]
    print(json.dumps(response, default=float))
