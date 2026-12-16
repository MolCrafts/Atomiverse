"""QE 7.6 pins for regressions/pw/nc-f-projectors (displaced Si2, scalar NC
f projectors and their f-free control, at Gamma and on the full 2x2x2 mesh).

``capture`` parses completed pw.x runs (``<case>.out`` next to each
``<case>.in``) into pins.jsonl: the final energy, the ordered total forces
and the total stress (parsed as in pin_periodic_dispersion.py). ``check``
compares native records to the pins, totals and the f effect (each
``<mesh>-f`` case minus its ``<mesh>-no-f`` control). Offline only: this
never runs QE.
"""

import argparse
import json
import math
import re
from pathlib import Path

from tools.qe_oracle.pin_periodic_dispersion import LIMITS, difference, digest, maxima
from tools.qe_oracle.pin_periodic_dispersion import parse

# The f channel must move QE's energy by more than the energy limit, or the
# case would not discriminate a missing f projector.
MINIMUM_F_EFFECT_HA = LIMITS["energy"]


def capture(args):
    with args.output.open("w") as output:
        for deck in sorted(args.decks.glob("*.in")):
            text = deck.read_text()
            count = int(re.search(r"nat=(\d+)", text)[1])
            upf = deck.parent / re.search(r"pseudo_dir='([^']*)'", text)[1] / \
                re.search(r"ATOMIC_SPECIES\s+Si\s+\S+\s+(\S+)", text)[1]
            out = deck.with_suffix(".out")
            pin = {"case": deck.stem, "version": "7.6", "command": args.command,
                   **parse(out.read_text(), count)}
            pin["sha256"] = {deck.name: digest(deck), out.name: digest(out),
                             upf.name: digest(upf)}
            output.write(json.dumps(pin, allow_nan=False) + "\n")


def load(path):
    return {record["case"]: record for record in map(json.loads, Path(path).read_text().splitlines())}


def control_of(name):
    """The f-free control of an f case (``gamma-f`` -> ``gamma-no-f``)."""
    if name.endswith("-no-f") or not name.endswith("-f"):
        return None
    return name[: -len("-f")] + "-no-f"


def compare(native, pins):
    """Totals and f effects of native records against the QE pins."""
    report, passed = [], True
    for name, record in sorted(native.items()):
        if name not in pins:
            raise ValueError(f"no pin for {name}")
        line = {"case": name, "total": maxima(record, pins[name])}
        ok = all(line["total"][key] <= LIMITS[key] for key in LIMITS)
        control = control_of(name)
        if control and control in native:
            oracle = difference(pins[name], pins[control])
            if abs(oracle["energy"]) <= MINIMUM_F_EFFECT_HA:
                raise ValueError(f"{name}: QE f effect does not exceed the energy limit")
            line["f_effect"] = maxima(difference(record, native[control]), oracle)
            ok &= all(line["f_effect"][key] <= LIMITS[key] for key in LIMITS)
        line["passed"] = ok
        report.append(line)
        passed &= ok
    return report, passed


def check(args):
    native = {}
    for path in args.native:
        native.update(load(path))
    report, passed = compare(native, load(args.pins))
    for line in report:
        print(json.dumps(line, allow_nan=False))
    worst = {key: max(line["total"][key] for line in report) for key in LIMITS}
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
