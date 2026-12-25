"""Check public MD output against archived scalar minima, including KKT errors."""

import json
import sys
from pathlib import Path

archive = Path(__file__).with_name("const-pot-bo-constrained.jsonl")
pins = {}
for line in archive.read_text().splitlines():
    pin = json.loads(line)
    for full in (0, 1):
        pins[pin["id"], pin["step"], full] = pin

for line in Path(sys.argv[1]).read_text().splitlines():
    if not line.startswith('{"id":'):
        continue
    record = json.loads(line)
    mode = record["id"]
    key = mode, record["step"], record["full"]
    pin = pins.pop(key)
    values = record["values"]
    full = record["full"]
    forces = pin["forces" if full else "electrode"]
    expected = []
    for i, charge in enumerate(pin["charges"]):
        expected.extend([pin["sites"][i][0], charge, *forces[i]])
    if mode == "split":
        expected.extend([pin["prescribed"][0], pin["psi"][0]])
    else:
        for i in range(2):
            expected.extend([pin["charges"][i], pin["psi"][i]])
    expected.extend(pin["stress"] if full else [0] * 6)
    expected.extend(
        [
            pin["delta"],
            pin["target"],
            pin["raw_neutrality"],
            abs(float(pin["shift"])),
            pin["pair"] if full else 0,
            pin["work"],
            pin["total"] if full else pin["work"],
        ]
    )
    for j, (got, want) in enumerate(zip(values, map(float, expected), strict=True)):
        tol = 1e-9 * abs(want) if want else 1e-12
        if not abs(got - want) <= tol:
            raise ValueError(f"{key} component {j}: {got} vs {want}")

    x, y = values[1], values[6]
    a, c, d = map(float, pin["elastance"])
    b, e = map(float, pin["electrolyte"])
    shift = float(pin["shift"])
    psi1 = values[16]
    psi2 = psi1 if mode == "split" else values[18]
    errors = [a * x + c * y + b - psi1 - shift, c * x + d * y + e - psi2 - shift]
    if mode in ("neutral", "global"):
        errors.append(x + y - float(pin["target"]))
    elif mode == "split":
        errors.append(x + y - float(pin["prescribed"][0]))
    else:
        for i, q in enumerate(pin["prescribed"]):
            if q is not None:
                errors.append((x, y)[i] - float(q))
    if not all(abs(error) <= 1e-12 for error in errors):
        raise ValueError(f"{key} stationarity/constraint errors {errors}")
    print(key, max(map(abs, errors)))

if pins:
    raise ValueError(f"missing results {list(pins)}")
