"""Check the CPU quadratic client's stdout against the OpenMM Reference deck."""

import json
import math
import sys
from pathlib import Path


def check(lines):
    pins = Path(__file__).with_name("openmm.jsonl").read_text().splitlines()
    rows = (line.split() for line in lines if line.strip() and not line.startswith("["))
    for row, pin in zip(rows, pins, strict=True):
        ref = json.loads(pin)
        case, step, x, y, z, energy, fx, fy, fz = row
        if (
            case != ref["case"]
            or int(step) != ref["step"]
            or list(map(float, (x, y, z))) != ref["position_A"]
        ):
            raise ValueError(
                f"trajectory mismatch at {ref['case']} step {ref['step']}: {row}"
            )
        expected = [ref["energy_eV"], *ref["force_eV_A"]]
        for value, target in zip((energy, fx, fy, fz), expected, strict=True):
            if not math.isclose(float(value), target, rel_tol=1e-9, abs_tol=0):
                raise ValueError(f"{case} step {step}: got {value}, expected {target}")
    print(f"Matched {len(pins)} CPU states against OpenMM Reference")


if __name__ == "__main__":
    check(sys.stdin)
