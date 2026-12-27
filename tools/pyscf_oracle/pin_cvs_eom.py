"""Record only complete, converged output from the archived CVS deck."""

import json
import sys

records = [json.loads(line) for line in sys.stdin]
for row, dimension in zip(records, [19, 55, 61, 114], strict=True):
    if (
        row["version"] != "2.15.1"
        or row["dimension"] != dimension
        or len(row["ip_ha"]) != 4
        or max(row["residual_ha"]) > 1e-9
    ):
        raise ValueError(row)
for row in records:
    print(json.dumps(row, allow_nan=False))
