"""Replay LAMMPS targets through the C++ diagnostic and Python forces."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from replay import DT, PINS, columns, compare, system


def replay(device, client):
    pins = PINS.with_name("ramp-20250722.jsonl")
    commands = []
    worst = 0.0
    records = list(map(json.loads, pins.read_text().splitlines()))
    if len(records) != 96:
        raise ValueError("Expected 16 checkpoints per style and temperature pair")
    x = np.indices((16, 16, 16)).reshape(3, -1).T + 0.5
    for pin in records:
        if pin["version"] != 20250722 or pin["span"] != [0, 8]:
            raise ValueError("Unexpected Langevin ramp pin")
        steps = pin["steps"]
        if not pin["continued"] or pin["step"] == 0:
            style, start, stop = pin["style"], pin["start"], pin["stop"]
            commands.append(f"{style} {start} {stop}")
            systems = []
            for first, last in ((start, stop), (1, 1)):
                md, frame = system(
                    x,
                    np.zeros_like(x),
                    np.ones(len(x)),
                    16.0,
                    first,
                    device=device,
                    temperature_stop=last,
                )
                if style == "respa":
                    md.set_respa([4])
                md.set_run_span(*pin["span"])
                systems.append((md, frame))
        commands[-1] += f" {steps} {pin['target']}"
        residuals = []
        for md, frame in systems:
            md.run(frame, steps)
            force = columns(frame, "f")
            velocity = columns(frame, "v")
            # At continued run(0) the stored kick still precedes the final half-step.
            drift = velocity - DT * force / 2 if pin["step"] else velocity
            residuals.append(force + drift)
        if pin["target"] == 0:
            error = compare(dict(f=residuals[0]), dict(f=np.zeros_like(force)), 1e-9)
        else:
            error = compare(
                dict(f=residuals[0]),
                dict(f=residuals[1] * np.sqrt(pin["target"])),
                1e-9,
            )
        worst = max(worst, error)
    subprocess.run([client], input="\n".join(commands) + "\n", text=True, check=True)
    print(
        json.dumps(
            dict(
                device=device,
                lammps=pin["version"],
                sequences=len(commands),
                worst=worst,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    replay(args.device, args.client.resolve())
