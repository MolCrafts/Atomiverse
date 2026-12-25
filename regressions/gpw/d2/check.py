"""Replay the public client against the archived Quickstep pins."""

import json
import math
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECKS = HERE.parents[2] / "tools/cp2k_oracle/inputs/gpw-d2"
PINS = {
    r["case"]: r
    for r in map(json.loads, (HERE / "pins.jsonl").read_text().splitlines())
}


def run(name):
    deck = (DECKS / f"{name}.inp").read_text()
    atoms = re.findall(r"^   ([HO]) (.*)$", deck, re.MULTILINE)
    scale = cutoff = 0.0
    if "TYPE DFTD2" in deck:
        scale = float(re.search(r"D2_SCALING (.*)", deck)[1])
        cutoff = 2 * float(re.search(r"R_CUTOFF \[bohr\] (.*)", deck)[1])
    data = [f"{len(atoms)} {scale} {cutoff}"]
    data.extend(f"{1 if z == 'H' else 8} {xyz}" for z, xyz in atoms)
    out = subprocess.check_output([sys.argv[1]], input="\n".join(data), text=True)
    dispersion, *values = map(float, out.split("GPW_D2 ")[1].splitlines()[0].split())
    expected = float(PINS[name]["dispersion_ha"] or 0)
    if not abs(dispersion - expected) <= 1e-9:
        raise ValueError(f"{name} dispersion {dispersion} vs {expected}")
    return name, values


def compare(label, actual, pin, limits):
    expected = [
        pin["energy_hartree"],
        *(v for row in pin["forces_hartree_per_bohr"] for v in row),
        *pin["stress"],
    ]
    errors = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
    maxima = [errors[0], max(errors[1:-3]), max(errors[-3:])]
    print(label, *maxima)
    if not all(map(math.isfinite, errors)) or any(
        e > t for e, t in zip(maxima, limits)
    ):
        raise ValueError(f"{label} exceeds {limits}")


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = dict(
            pool.map(run, [n for n in PINS if not n.startswith("analytic_")])
        )
    for name, pin in PINS.items():
        case = name.removeprefix("analytic_")
        if case == name:
            compare(name, results[name], pin["values"], (5e-6, 5e-5, 5e-5))
        for key, delta in pin.items():
            if key.startswith("minus_"):
                control = key.removeprefix("minus_").removeprefix("analytic_")
                difference = [
                    a - b for a, b in zip(results[case], results[control], strict=True)
                ]
                compare(f"{name} {key}", difference, delta, (1e-9, 5e-6, 2e-9))
