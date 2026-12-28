"""Extract one converged CP2K metallic Al ENERGY_FORCE calculation."""

import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

from benchmarks.periodic.adapters import cp2k_observables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--atoms", type=int, choices=(4, 8, 32), required=True)
    args = parser.parse_args()
    text = args.output.read_text()
    system = SimpleNamespace(spin=0, atomic_numbers=[13] * args.atoms)
    version, data = cp2k_observables(text, system, stress_kind=None)
    (steps,) = re.findall(r"SCF run converged in\s+(\d+) steps", text)
    (entropy,) = re.findall(r"Electronic entropic energy:\s+(\S+)", text)
    points = [
        list(map(float, row.split()))
        for row in re.findall(r"BRILLOUIN\|\s+\d+\s+([^\n]+)", text)
    ]
    expected = [
        [0.16667, 0.25, 0, 0],
        [0.16667, -0.25, 0, 0],
        [0.33333, 0, 0.25, 0.25],
        [0.33333, 0, -0.25, -0.25],
    ]
    if points != expected or float(entropy) >= 0 or text.count("ENERGY|") != 1:
        raise ValueError("Expected one full weighted mesh with negative -TS")
    blocks = text.split("MO| EIGENVALUES AND OCCUPATION NUMBERS FOR K POINT ")[1:]
    if len(blocks) != len(points):
        raise ValueError("Missing final occupations")
    count = 0.0
    for i, block in enumerate(blocks, 1):
        occ = [
            float(line.split()[-1])
            for line in block.split("MO| Sum:")[0].splitlines()
            if re.match(r" MO\|\s+\d+\s", line)
        ]
        if (
            int(block.split()[0]) != i
            or len(occ) != 13 * args.atoms
            or occ[-1] != 0
            or not any(0 < x < 2 for x in occ)
        ):
            raise ValueError("Unexpected band count, occupation or tail")
        count += sum(occ) * (1 if i <= 2 else 2) / 6
    if abs(count - 3 * args.atoms) > 5e-7 * len(occ):
        raise ValueError("Weighted electron count outside print precision")
    data.update(
        cp2k=version,
        iterations=int(steps),
        minus_ts=float(entropy),
        electrons=count,
        bands=len(occ),
        mesh=points,
    )
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
