"""QE 7.6 pins for regressions/pw/mp-density-boundary (collinear LSDA,
Methfessel-Paxton order 1, Gamma; a reference H3 cell and its +-0.2 % xx
strains).

``capture`` parses completed pw.x runs (``<case>.out`` next to each
``<case>.in``) into pins.jsonl: the final energy, the ordered total forces,
the total stress (parsed as in pin_periodic_dispersion.py) and QE's
``smearing contrib. (-TS)``. ``check`` compares native records to the pins.
Offline only: this never runs QE.
"""

import argparse
import json
import math
import re
from pathlib import Path

from tools.qe_oracle.pin_periodic_dispersion import LIMITS, digest, maxima, number
from tools.qe_oracle.pin_periodic_dispersion import parse as parse_totals

# The only pseudopotential the decks read (CP2K GTH_POTENTIALS H GTH-PBE-q1).
PSEUDOPOTENTIAL = "regressions/pw/pbe-family/qe-inputs/h3-uks-rpbe/H_GTH_PBE_q1.gth"
# -TS [Ha] is part of the energy; it gets the energy limit.
SMEARING_LIMIT = LIMITS["energy"]


def parse(text, count):
    """Totals of one QE run plus its smearing term -TS [Ha]."""
    pin = parse_totals(text, count)
    lines = text.splitlines()
    rows = [index for index, line in enumerate(lines)
            if re.match(r"\s*smearing contrib\. \(-TS\)\s*=", line)]
    if len(rows) != 1:
        raise ValueError("expected one QE smearing contrib. (-TS) line")
    pin["lines"][rows[0] + 1] = lines[rows[0]]
    pin["lines"] = dict(sorted(pin["lines"].items()))
    pin["smearing"] = number(re.search(r"=\s*(\S+)\s+Ry", lines[rows[0]])[1]) / 2
    return pin


def capture(args):
    root = Path(__file__).resolve().parents[2]
    with args.output.open("w") as output:
        for deck in sorted(args.decks.glob("*.in")):
            text = deck.read_text()
            count = int(re.search(r"nat=(\d+)", text)[1])
            out = deck.with_suffix(".out")
            pin = {"case": deck.stem, "version": "7.6", "command": args.command,
                   **parse(out.read_text(), count)}
            pin["sha256"] = {deck.name: digest(deck), out.name: digest(out),
                             Path(PSEUDOPOTENTIAL).name: digest(root / PSEUDOPOTENTIAL)}
            output.write(json.dumps(pin, allow_nan=False) + "\n")


def load(path):
    return {record["case"]: record for record in map(json.loads, Path(path).read_text().splitlines())}


def compare(native, pins):
    """Totals and -TS of native records against the QE pins."""
    report, passed = [], True
    for name, record in sorted(native.items()):
        if name not in pins:
            raise ValueError(f"no pin for {name}")
        total = maxima(record, pins[name])
        total["smearing"] = abs(record["smearing"] - pins[name]["smearing"])
        if not math.isfinite(total["smearing"]):
            raise ValueError("nonfinite smearing residual")
        ok = all(total[key] <= LIMITS[key] for key in LIMITS) and total["smearing"] <= SMEARING_LIMIT
        report.append({"case": name, "passed": ok, "total": total})
        passed &= ok
    return report, passed


def check(args):
    native = {}
    for path in args.native:
        native.update(load(path))
    report, passed = compare(native, load(args.pins))
    for line in report:
        print(json.dumps(line, allow_nan=False))
    worst = {key: max(line["total"][key] for line in report) for key in report[0]["total"]}
    print(json.dumps({"cases": len(report), "max_total": worst, "passed": passed}))
    raise SystemExit(not passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    pin = commands.add_parser("capture", help="parse <case>.out files into pins")
    pin.add_argument("--decks", type=Path, required=True, help="the case's qe/ folder")
    pin.add_argument("--command", required=True, help="the exact pw.x invocation")
    pin.add_argument("--output", type=Path, required=True)
    pin.set_defaults(run=capture)
    gate = commands.add_parser("check", help="compare native records to the pins")
    gate.add_argument("pins", type=Path)
    gate.add_argument("native", type=Path, nargs="+")
    gate.set_defaults(run=check)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
