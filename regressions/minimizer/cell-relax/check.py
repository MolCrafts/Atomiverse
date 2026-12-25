"""Compare the public client's tag-ordered output with OpenMM and exact endpoints."""

import json
import math
import sys
from pathlib import Path

pins = {}
for line in Path(__file__).with_name("openmm.jsonl").read_text().splitlines():
    pin = json.loads(line)
    pins[pin["case"]] = pin
pins["reduced"] = pins["aniso"]

# Independent endpoints. In the two tensile runs the cap is reached on
# every step, so the exact scale after n steps is (9/8)**n.
for name, scale, step, rest in [
    ("zero", 1, 0, 3),
    ("minimum", 9 / 8, 0, 3.375),
    ("uphill", 1, 1.25, 4),
    ("two", (9 / 8) ** 2, 0, 4),
    ("four", (9 / 8) ** 4, 0, 4),
]:
    direction = [-2 / 3, 1 / 3, 2 / 3]
    extension = scale * (3 + 2 * step) - rest
    pins[name] = {
        "box_A": [16 * scale] * 3,
        "xyz_A": [
            [scale * (x + sign * step * u) for x, u in zip(row, direction, strict=True)]
            for sign, row in zip((1, -1), pins["initial"]["xyz_A"], strict=True)
        ],
        "energy_eV": 2 * extension**2,
        "force_eV_A": [
            [-sign * 4 * extension * u for u in direction] for sign in (1, -1)
        ],
    }

for line in sys.stdin:
    name, steps, converged, *values = line.split()
    pin = pins.pop(name)
    count = {"lj": 0, "initial": 0, "zero": 2, "two": 2, "four": 4}.get(name, 1)
    if int(steps) != count or int(converged) != int(name in ("zero", "minimum")):
        raise ValueError(f"{name}: unexpected termination {steps} {converged}")
    box = pin["box_A"]
    xyz = pin["xyz_A"]
    forces = pin["force_eV_A"]
    d = [math.remainder(a - b, length) for a, b, length in zip(*xyz, box, strict=True)]
    virial = [
        d[i] * forces[0][j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    ]
    c = 1 if name == "reduced" else 1602176.634
    pressure = [w * c / math.prod(box) for w in virial[:3]]
    mean = sum(pressure) / 3
    if name in ("aniso", "reduced"):
        residual = max(abs(p - c / 4096) for p in pressure[:2])
    else:
        target = {"outside": -1e6, "two": -1e6, "four": -1e6, "inside": 1e6}.get(
            name, 0
        )
        residual = abs(mean - target)
    # No optimizer phase has published pressure at budget zero.
    if not count:
        mean = residual = 0
    expected = [
        pin["energy_eV"],
        mean,
        residual,
        *box,
        *xyz[0],
        *forces[0],
        *xyz[1],
        *forces[1],
        *virial,
    ]
    exact = set()
    if name in ("aniso", "reduced"):
        exact.update((5, 8, 14))
    if name in ("zero", "uphill", "initial", "lj"):
        exact.update((3, 4, 5))
    errors = []
    for index, (actual, ref) in enumerate(
        zip(map(float, values), expected, strict=True)
    ):
        if not math.isfinite(actual) or not math.isclose(
            actual, ref, rel_tol=0 if index in exact else 1e-9
        ):
            raise ValueError(f"{name} component {index}: {actual} expected {ref}")
        errors.append(abs(actual / ref - 1) if ref else 0)
    print(json.dumps({"case": name, "max_relative": max(errors), "errors": errors}))
if pins:
    raise ValueError(f"missing cases {list(pins)}")
