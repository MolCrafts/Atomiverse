"""Compare a single native final-state record to an independent QE pin."""

import argparse
import json
import math
from pathlib import Path


def compare(native, reference):
    limits = {"energy": 1e-5, "forces": 1e-4, "kb": 1e-4, "stress": 2e-3}
    errors = {}
    for key in (*limits, "without_kb"):
        actual = native[key]
        target = reference["forces" if key == "without_kb" else key]
        if key == "energy":
            actual, target = [actual], [target]
        elif len(actual) != 6 or len(target) != 6:
            raise ValueError(f"expected six {key} components")
        errors[key] = [value - oracle for value, oracle in zip(actual, target)]
        if not all(map(math.isfinite, errors[key])):
            raise ValueError(f"nonfinite {key} residual")
    passed = all(max(map(abs, errors[key])) <= limit for key, limit in limits.items())
    omitted = max(map(abs, errors["without_kb"])) > limits["forces"]
    return {"residuals": errors, "omission_fails": omitted, "passed": passed and omitted}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    report = compare(json.loads(args.native.read_text()), json.loads(args.reference.read_text()))
    print(json.dumps(report, allow_nan=False))
    raise SystemExit(not report["passed"])
