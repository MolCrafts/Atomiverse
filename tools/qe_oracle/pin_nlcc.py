"""QE 7.6 pins for regressions/pw/nlcc (scalar NC nonlinear core correction,
PBE at Gamma on a displaced Si2 cell; restricted Fermi-Dirac and fixed
collinear spin, each with the PseudoDojo core and its core-free control).

``capture`` parses completed pw.x runs (``<case>.out`` next to each
``<case>.in``) into pins.jsonl: the final energy, QE's ``smearing contrib.
(-TS)`` (zero for fixed occupations), the ordered total forces and the total
stress (parsed as in pin_periodic_dispersion.py), after checking that QE read
the core correction exactly for the ``-on`` decks. ``check`` compares native
records to the pins: totals, and each ``<spin>-on`` minus ``<spin>-off`` core
effect, which must itself exceed the limits so the gate sees the core.
Offline only: this never runs QE.
"""

import argparse
import json
import math
import re
from pathlib import Path

from tools.qe_oracle.pin_mp_density_boundary import parse as parse_smeared
from tools.qe_oracle.pin_periodic_dispersion import LIMITS, digest, maxima
from tools.qe_oracle.pin_periodic_dispersion import parse as parse_totals

# The archived UPF; Si-off.upf is it without PP_NLCC and core_correction="F".
PSEUDOPOTENTIAL = "regressions/pw/nlcc/Si.upf"
# -TS [Ha] is part of the energy; it gets the energy limit.
SMEARING_LIMIT = LIMITS["energy"]


def parse(text, count, core):
    """Totals and -TS [Ha] of one QE run that read (or not) a core."""
    label = "Pseudo is Norm-conserving" + (" + core correction" if core else "") + ", Zval"
    if text.count(label) != 1:
        raise ValueError("QE did not read the expected core control")
    if "smearing contrib. (-TS)" in text:
        return parse_smeared(text, count)
    return {**parse_totals(text, count), "smearing": 0.0}


def capture(args):
    root = Path(__file__).resolve().parents[2]
    with args.output.open("w") as output:
        for deck in sorted(args.decks.glob("*.in")):
            text = deck.read_text()
            count = int(re.search(r"nat=(\d+)", text)[1])
            out = deck.with_suffix(".out")
            pin = {"case": deck.stem, "version": "7.6", "command": args.command,
                   **parse(out.read_text(), count, deck.stem.endswith("-on"))}
            pin["sha256"] = {deck.name: digest(deck), out.name: digest(out),
                             Path(PSEUDOPOTENTIAL).name: digest(root / PSEUDOPOTENTIAL)}
            output.write(json.dumps(pin, allow_nan=False) + "\n")


def load(path):
    return {record["case"]: record for record in map(json.loads, Path(path).read_text().splitlines())}


def core_effect(records, spin):
    """<spin>-on minus <spin>-off of energy, forces and stress."""
    on, off = records[spin + "-on"], records[spin + "-off"]
    return {"energy": on["energy"] - off["energy"],
            **{key: [a - b for a, b in zip(on[key], off[key])] for key in ("forces", "stress")}}


def compare(native, pins):
    """Totals and -TS per case, then the core effect per spin channel."""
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
    for spin in sorted({name.rsplit("-", 1)[0] for name in native}):
        if not {spin + "-on", spin + "-off"} <= native.keys():
            continue
        effect, oracle = core_effect(native, spin), core_effect(pins, spin)
        residual = maxima(effect, oracle)
        size = maxima(oracle, {"energy": 0, "forces": [0] * len(oracle["forces"]),
                               "stress": [0] * 6})
        ok = (all(residual[key] <= 2 * LIMITS[key] for key in LIMITS)
              and all(size[key] > LIMITS[key] for key in LIMITS))
        report.append({"core_effect": spin, "passed": ok, "residual": residual, "oracle": size})
        passed &= ok
    return report, passed


def check(args):
    native = {}
    for path in args.native:
        native.update(load(path))
    report, passed = compare(native, load(args.pins))
    for line in report:
        print(json.dumps(line, allow_nan=False))
    totals = [line["total"] for line in report if "total" in line]
    worst = {key: max(total[key] for total in totals) for key in totals[0]}
    print(json.dumps({"cases": len(totals), "max_total": worst, "passed": passed}))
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
