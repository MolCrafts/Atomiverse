"""Feed the archived public client and compare with the OpenMM pins."""

import argparse
import json
import math
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("client")
parser.add_argument("--model", choices=("obc1", "obc2"), default="obc2")
parser.add_argument(
    "--evaluator",
    choices=("obc1", "obc2"),
    help="override the Python model for a negative control",
)
args = parser.parse_args()
root = Path(__file__).resolve().parent
inputs_dir = root.parents[2] / "tools/openmm_oracle/inputs"
deck = json.loads((inputs_dir / "gb_obc2.json").read_text())
if args.model == "obc1":
    extra = json.loads((inputs_dir / "gb_obc1.json").read_text())
    deck["cases"].extend(extra["cases"])
    deck["gamma"] = extra["ace_coefficient"] / (4 * math.pi)
pin_path = root.parent / f"gb_{args.model}" / "openmm.jsonl"
pins = [json.loads(line) for line in pin_path.read_text().splitlines()]
command = [args.client]
if args.evaluator or args.model == "obc1":
    command.extend(["--model", args.evaluator or args.model])
inputs = []
expected = []
for case, pin in zip(deck["cases"], pins, strict=True):
    if case["name"] != pin["name"]:
        raise ValueError("pin order differs from input")
    for channel in ("total", "polar", "ace"):
        gamma = 0 if channel == "polar" else deck["gamma"]
        inputs.extend(
            [
                len(case["atoms"]),
                len(deck["types"]),
                int(case.get("bond", False)),
                case.get("box", 0),
                case.get("cutoff", 0),
                gamma,
                deck["solute"],
                deck["solvent"],
                pin["K"],
            ]
        )
        for pair in deck["types"]:
            inputs.extend(pair)
        for kind, charge, *xyz in case["atoms"]:
            inputs.extend([kind, 0 if channel == "ace" else charge, *xyz])
        ref = pin[channel]
        values = [
            ref["energy"],
            0 if channel == "ace" else pin["polar"]["energy"],
            0 if channel == "polar" else pin["ace"]["energy"],
            *pin["radii"],
        ]
        for force in ref["forces"]:
            values.extend(force)
        expected.append((case["name"], channel, values + ref["virial"]))

result = subprocess.run(
    command,
    input=" ".join(map(str, inputs)),
    text=True,
    stdout=subprocess.PIPE,
    check=True,
)
for (name, channel, values), line in zip(
    expected, result.stdout.splitlines(), strict=True
):
    actual = list(map(float, line.split()))
    for i, (a, b) in enumerate(zip(actual, values, strict=True)):
        if not math.isclose(a, b, rel_tol=1e-8, abs_tol=0 if b else 1e-10):
            raise ValueError(f"{name} {channel} component {i}: got {a}, expected {b}")
    print(name, channel, actual)
