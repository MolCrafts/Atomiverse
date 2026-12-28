"""Compare the public client's tag-ordered output with OpenMM and exact endpoints."""

import argparse
import json
import math
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
subset = parser.add_mutually_exclusive_group()
subset.add_argument(
    "--joint", action="store_true", help="check replay.py --joint output"
)
subset.add_argument(
    "--python", action="store_true", help="check replay_python.py output"
)
args = parser.parse_args()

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

if args.joint:
    pins = {name: pins[name] for name in ("joint", "uphill", "zero")}
elif args.python:
    pins = {name: pins[name] for name in ("aniso", "reduced")}
    for budget in (0, 1, 8, 31, 32, 33, 64, 65, 2**40, "control"):
        box = [18, 14, 16] if budget else [16, 16, 16]
        pins[f"masked-{budget}"] = {
            "box_A": box,
            "xyz_A": [
                [
                    (1 + 4 * (i // 2) + 2 * (i % 2) * (i // 2 == d)) * box[d] / 16
                    for d in range(3)
                ]
                for i in range(6)
            ],
            "energy_eV": 0.5 if budget else 0.75,
            "force_eV_A": [
                [0 if budget else -1, 0, 0],
                [0 if budget else 1, 0, 0],
                [0, 0 if budget else 1, 0],
                [0, 0 if budget else -1, 0],
                [0, 0, -2],
                [0, 0, 2],
            ],
            "virial": [0, 0, 4, 0, 0, 0] if budget else [2, -2, 4, 0, 0, 0],
        }

for line in sys.stdin:
    name, steps, converged, *values = line.split()
    if name not in pins:
        raise ValueError(f"unexpected or duplicate case {name}")
    pin = pins.pop(name)
    masked = name.startswith("masked-")
    count = {"lj": 0, "initial": 0, "masked-0": 0, "zero": 2, "two": 2, "four": 4}.get(
        name, 1
    )
    success = name in ("zero", "minimum") or (
        masked and count == 1 and name != "masked-control"
    )
    if int(steps) != count or int(converged) != int(success):
        raise ValueError(f"{name}: unexpected termination {steps} {converged}")
    if args.python and values.pop(0) != ("stress_converged" if success else "-"):
        raise ValueError(f"{name}: unexpected stop reason")
    box = pin["box_A"]
    xyz = pin["xyz_A"]
    forces = pin["force_eV_A"]
    if masked:
        virial = pin["virial"]
    else:
        d = [
            math.remainder(a - b, length)
            for a, b, length in zip(*xyz, box, strict=True)
        ]
        virial = [
            d[i] * forces[0][j]
            for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
        ]
    c = 1 if name == "reduced" else 1602176.634
    pressure = [w * c / math.prod(box) for w in virial]
    mean = sum(pressure[:3]) / 3
    if masked:
        residual = max(map(abs, pressure[: 3 if name == "masked-control" else 2]))
    elif name in ("aniso", "reduced"):
        residual = max(abs(p - c / 4096) for p in pressure[:2])
    else:
        target = {"outside": -1e6, "two": -1e6, "four": -1e6, "inside": 1e6}.get(
            name, 0
        )
        residual = abs(mean - target)
    # No optimizer phase has published pressure at budget zero.
    if not count and not args.python:
        mean = residual = 0
    expected = [
        pin["energy_eV"],
        mean,
        residual,
        *box,
        *(v for r, f in zip(xyz, forces, strict=True) for v in (*r, *f)),
        *virial,
    ]
    if args.python:
        expected.extend(pressure)
    exact = set()
    if masked or name in ("aniso", "reduced"):
        exact.add(5)
        exact.update(range(8, 6 + 6 * len(xyz), 6))
    if name == "masked-0":
        exact.update(range(3, 6))
        for i in range(len(xyz)):
            exact.update(range(6 + 6 * i, 9 + 6 * i))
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
