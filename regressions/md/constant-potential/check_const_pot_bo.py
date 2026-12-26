"""Check public MD output against archived scalar minima, including KKT errors."""

import json
import math
import sys
from pathlib import Path

archive = Path(__file__).with_name("const-pot-bo-constrained.jsonl")
pins = {}
for line in archive.read_text().splitlines():
    pin = json.loads(line)
    for full in (0, 1):
        pins[pin["id"], pin["step"], full] = pin


def read_records(path):
    records = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith('{"id":'):
            continue
        record = json.loads(line)
        key = record["id"], record["step"], record["full"]
        if key in records or key not in pins:
            raise ValueError(f"{path}: duplicate or unknown key {key}")
        values = record["values"]
        if not all(map(math.isfinite, values)):
            raise ValueError(f"{path}: nonfinite value in {key}")
        records[key] = values
    if len(records) != 24 or records.keys() != pins.keys():
        raise ValueError(
            f"{path}: expected 24 records, missing {pins.keys() - records.keys()}"
        )
    return records


if len(sys.argv) not in (2, 3):
    raise SystemExit("usage: check_const_pot_bo.py RESULT [CUDA_RESULT]")
results = [read_records(path) for path in sys.argv[1:]]


def check(key, values, cpu):
    mode, _, full = key
    pin = pins[key]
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

        if cpu is not None:
            ref = cpu[j]
            tol = 1e-9 * abs(ref) if want else 1e-12
            if abs(got - ref) > tol:
                raise ValueError(f"{key} component {j}: CUDA {got} vs CPU {ref}")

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


for key in pins:
    check(key, results[0][key], None)
    if len(results) == 2:
        check(key, results[1][key], results[0][key])
