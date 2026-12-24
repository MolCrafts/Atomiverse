#!/usr/bin/env python3
"""Compare one public Evaluate dimer with its single-rank LAMMPS pin."""

import json
import math
import sys
from pathlib import Path

style, pins, result = sys.argv[1:]
(reference,) = (
    row[style]
    for row in map(json.loads, Path(pins).read_text().splitlines())
    if style in row
)
actual = json.loads(Path(result).read_text())
fields = [
    "pe",
    "fx1",
    "fy1",
    "fz1",
    "fx2",
    "fy2",
    "fz2",
    "xx",
    "yy",
    "zz",
    "xy",
    "xz",
    "yz",
]
errors = {}
for key, value, target in zip(fields, actual, reference, strict=True):
    if not math.isfinite(value) or not math.isfinite(target) or target == 0:
        raise ValueError(f"{key}: expected finite data and a nonzero pin")
    errors[key] = abs(value - target) / abs(target)

print(json.dumps({"style": style, "relative_errors": errors}, allow_nan=False))
if max(errors.values()) > 1e-8:
    sys.exit(f"{style}: {max(errors, key=errors.get)} exceeds 1e-8")
