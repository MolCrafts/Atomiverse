"""Capture completed QE 7.6 same-element PW runs."""
import argparse
import json
from pathlib import Path

from tools.qe_oracle.pin_periodic_dispersion import LIMITS, digest, parse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("decks", "outputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--command", required=True)
    args = parser.parse_args()
    records = []
    for name in ("original", "permuted", "reassigned"):
        deck = args.decks / f"{name}.in"
        output = args.outputs / f"{name}.out"
        providers = args.decks.parent.parent / "nc-f-projectors"
        files = [deck, output, providers / "Si-f.upf", providers / "Si-no-f.upf"]
        pin = parse(output.read_text(), 8)
        pin.update(case=name, program="QE 7.6", command=args.command.replace("<case>", name),
                   limits=LIMITS, sha256={p.name: digest(p) for p in files})
        records.append(json.dumps(pin, allow_nan=False) + "\n")
    args.output.write_text("".join(records))
