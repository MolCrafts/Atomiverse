"""Validate and format the Parry arithmetic deck's printed records."""

import json
import math
import sys

seen = set()
for line in sys.stdin:
    row = json.loads(line)
    name = row["name"]
    if name in seen or not row["mpmath"] or len(row["settings"]) < 3:
        raise ValueError(name)
    seen.add(name)
    values = row["values"]
    if (
        len(values) < 13
        or (len(values) - 7) % 3
        or not all(math.isfinite(float(x)) for x in [row["zero"], *values])
    ):
        raise ValueError(name)
    print(json.dumps(row))
if not seen:
    raise ValueError("No Parry records")
