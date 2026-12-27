"""Feed the archived public client and compare with the OpenMM pins."""

import argparse
import math
import subprocess
from obc_cases import cases

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("client")
parser.add_argument("--model", choices=("obc1", "obc2"), default="obc2")
parser.add_argument(
    "--evaluator",
    choices=("obc1", "obc2"),
    help="override the Python model for a negative control",
)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
args = parser.parse_args()
deck, pins = cases(args.model)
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


def observe(device):
    result = subprocess.run(
        command + (["--device", device] if device == "cuda" else []),
        input=" ".join(map(str, inputs)),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    return [list(map(float, line.split())) for line in result.stdout.splitlines()]


actual = observe(args.device)
cpu = observe("cpu") if args.device == "cuda" else actual
for (name, channel, values), output, host in zip(expected, actual, cpu, strict=True):
    for i, (a, b, c) in enumerate(zip(output, values, host, strict=True)):
        if not math.isfinite(a) or not math.isclose(
            a, b, rel_tol=1e-8, abs_tol=0 if b else 1e-10
        ):
            raise ValueError(f"{name} {channel} component {i}: got {a}, expected {b}")
        if not math.isclose(a, c, rel_tol=1e-9, abs_tol=0 if b else 1e-10):
            raise ValueError(f"{name} {channel} component {i}: CUDA {a}, CPU {c}")
    print(name, channel, output)
