"""Check public CHARMM replay JSON lines against the three LAMMPS archives."""

import argparse
import json
import math
from pathlib import Path


def values(row):
    if "energy" in row:
        lj, coul, _, total = row["energy"]
        pair = lj + coul
    else:
        total, pair = row["pe"], row["pair"]
    if len(row["force"]) != 27 or len(row["virial"]) != 6:
        raise ValueError(f"Invalid shape for {row['case']}")
    return [total, pair, row["edihed"], *row["force"], *row["virial"]]


def compare(actual, expected, tolerance):
    worst = 0.0
    for i, (a, e) in enumerate(zip(values(actual), values(expected), strict=True)):
        error = abs(a - e)
        if not math.isfinite(error) or error > (tolerance * abs(e) if e else 1e-12):
            raise ValueError(f"{actual['case']} component {i}: {a} vs {e}")
        if e:
            worst = max(worst, error / abs(e))
    return worst


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--isolated", action="store_true")
parser.add_argument("cpu")
parser.add_argument("cuda", nargs="*")
args = parser.parse_args()

pins = {}
for stem in ("isolated",) if args.isolated else ("lammps", "lj", "coul"):
    with Path(__file__).with_name(stem + ".jsonl").open() as source:
        for row in map(json.loads, source):
            if row["version"] != 20250722 or row["case"] in pins:
                raise ValueError("Unexpected LAMMPS version or duplicate pin")
            pins[row["case"]] = row

drivers = ("Evaluate", "MD")
required = {(driver, case) for driver in drivers for case in pins}
cpu = {}
for path in [args.cpu, *args.cuda]:
    seen = set()
    failures = []
    rejected = 0
    external = parity = 0.0
    with Path(path).open() as source:
        for row in map(json.loads, source):
            key = row["driver"], row["case"]
            if key not in required or key in seen:
                raise ValueError(f"Unexpected or repeated result {key}")
            seen.add(key)
            if row["case"].startswith("duplicate"):
                if row.get("rejected") != "total endpoint weight exceeds one":
                    raise ValueError(f"Expected endpoint rejection for {key}")
                rejected += 1
                continue
            try:
                external = max(external, compare(row, pins[row["case"]], 1e-8))
            except ValueError as error:
                failures.append(f"{key} vs LAMMPS: {error}")
            if path == args.cpu:
                cpu[key] = row
            else:
                try:
                    parity = max(parity, compare(row, cpu[key], 1e-9))
                except ValueError as error:
                    failures.append(f"{key} vs CPU: {error}")
    if seen != required or len(seen) != 54 or rejected != 6:
        raise ValueError(
            f"Expected 48 numerical results and 6 rejections. Missing {required - seen}"
        )
    if failures:
        raise ValueError("\n".join(failures))
    print(
        json.dumps(
            {
                "source": path,
                "rejected": rejected,
                "max_relative_lammps": external,
                "max_relative_cpu": parity,
            }
        )
    )
