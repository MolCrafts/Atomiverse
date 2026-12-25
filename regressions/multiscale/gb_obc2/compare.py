"""Feed the archived public client and compare with the OpenMM pins."""

import json
import math
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
deck = json.loads(
    (root.parents[2] / "tools/openmm_oracle/inputs/gb_obc2.json").read_text()
)
pins = [json.loads(line) for line in (root / "openmm.jsonl").read_text().splitlines()]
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
    [sys.argv[1]],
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
