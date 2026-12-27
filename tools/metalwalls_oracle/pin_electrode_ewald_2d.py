"""Validate complete, converged literature records without evaluating the kernel."""

import json
import math
import sys
from pathlib import Path

cases = json.loads(
    (
        Path(__file__).parent / "inputs/literature/electrode_ewald_2d_cases.json"
    ).read_text()
)
for line in sys.stdin:
    r = json.loads(line)
    box, atoms = cases.pop(r["name"])
    m = sum(row[3] > 0 for row in atoms)
    sizes = dict(
        A=m * m,
        b=m,
        Q=m,
        offset=1,
        potential=m,
        terms=3,
        U=1,
        omega=1,
        forces=3 * len(atoms),
        net=1,
        balance=3,
        virial=6,
    )
    if (
        r["inputs"] != [box, atoms]
        or r["units"] != "metal"
        or r["mpmath"] != "1.4.1"
        or r["settings"]
        != [
            [70, 3, 9, "0.5"],
            [100, 3, 9, "0.5"],
            [100, 4, 9, "0.5"],
            [100, 4, 11, "0.5"],
            [100, 4, 11, "0.56"],
        ]
    ):
        raise ValueError("unexpected deck or convergence settings")
    for key, size in sizes.items():
        v = r["values"][key]
        if (
            len(v) != size
            or not all(map(math.isfinite, v))
            or (key in ("balance", "net") and any(v))
        ):
            raise ValueError(key)
    print(line, end="")
if cases:
    raise ValueError("missing cases")
