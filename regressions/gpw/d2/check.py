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


def run(client, name):
    deck = (DECKS / f"{name}.inp").read_text()
    atoms = re.findall(r"^   ([HO]) (.*)$", deck, re.MULTILINE)
    scale = cutoff = 0.0
    if "TYPE DFTD2" in deck:
        scale = float(re.search(r"D2_SCALING (.*)", deck)[1])
        cutoff = 2 * float(re.search(r"R_CUTOFF \[bohr\] (.*)", deck)[1])
    data = [f"{len(atoms)} {scale} {cutoff}"]
    data.extend(f"{1 if z == 'H' else 8} {xyz}" for z, xyz in atoms)
    out = subprocess.check_output([client], input="\n".join(data), text=True)
    dispersion, *values = map(float, out.split("GPW_D2 ")[1].splitlines()[0].split())
    expected = float(PINS[name]["dispersion_ha"] or 0)
    if not abs(dispersion - expected) <= 1e-9:
        raise ValueError(f"{name} dispersion {dispersion} vs {expected}")
    return name, (dispersion, values)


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


def replay(client):
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = dict(
            pool.map(
                lambda name: run(client, name),
                [n for n in PINS if not n.startswith("analytic_")],
            )
        )
    observables = {}
    for name, pin in PINS.items():
        case = name.removeprefix("analytic_")
        dispersion, values = results[case]
        if case == name:
            compare(name, values, pin["values"], (5e-6, 5e-5, 5e-5))
            observables[f"{name} total"] = values
            observables[f"{name} dispersion"] = [dispersion]
        for key, delta in pin.items():
            if key.startswith("minus_"):
                control = key.removeprefix("minus_").removeprefix("analytic_")
                difference = [
                    a - b for a, b in zip(values, results[control][1], strict=True)
                ]
                label = f"{name} {key}"
                compare(label, difference, delta, (1e-9, 5e-6, 2e-9))
                observables[label] = difference
    return observables, results


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: check.py CLIENT [CUDA_CLIENT]")
    cpu, cpu_grid = replay(sys.argv[1])
    if len(sys.argv) == 3:
        cuda, cuda_grid = replay(sys.argv[2])
        # Print every electronic baseline before raising on any mismatch.
        for name, (_, reference) in cpu_grid.items():
            actual = cuda_grid[name][1]
            errors = [
                abs(a - b) / abs(a) if a else (0.0 if b == 0 else None)
                for a, b in zip(reference, actual, strict=True)
            ]
            print(
                json.dumps(
                    {
                        "grid": name,
                        "cpu": reference,
                        "cuda": actual,
                        "relative_errors": errors,
                    }
                )
            )
        for label, reference in cpu.items():
            for i, (a, b) in enumerate(zip(reference, cuda[label], strict=True)):
                if not (
                    math.isfinite(a)
                    and math.isfinite(b)
                    and abs(a - b) <= 1e-9 * abs(a)
                ):
                    raise ValueError(f"{label}[{i}] CPU {a} vs CUDA {b}")
