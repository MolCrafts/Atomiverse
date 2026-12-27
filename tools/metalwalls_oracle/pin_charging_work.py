"""Validate and format the charging-work literature deck's printed records."""

import json
import math
import sys

seen = set()
for line in sys.stdin:
    row = json.loads(line)
    name = row["name"]
    work = row["work_eV"]
    if not isinstance(name, str) or not name or name in seen or not math.isfinite(work):
        raise ValueError(row)
    seen.add(name)
    print("MetalWalls JOSS 5, 2373 (2020), eq. 6", name, "eV", work)
if not seen:
    raise ValueError("No charging-work records")
