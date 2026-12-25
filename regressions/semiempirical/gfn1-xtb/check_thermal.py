"""Compare the public integer limit or a diagnostic thermal output with xtb."""

import json
import math
import subprocess
import sys
from pathlib import Path


def check(pin, row):
    a, *values = map(float, row.split()[1:])
    n = len(pin["Z"])
    forces = values[: 3 * n]

    def gate(label, x, y, tolerance):
        if not abs(x - y) <= tolerance:
            raise ValueError(
                (pin["case"], pin["temperature_K"], label, x, y, tolerance)
            )

    gate("free energy", a, pin["free_energy_Eh"] * 27.211386245988, 1e-4)
    for i, (f, g) in enumerate(zip(forces, pin["gradient_Eh_bohr"], strict=True)):
        gate(f"force {i}", f, -g * 27.211386245988 * 1.8897261245650618, 1e-4)
    if pin["temperature_K"] == 0:
        if pin["case"] == "ch4":
            gate("6.7.1 energy", a, -4.274232224875 * 27.211386245988, 0.020)
        elif pin["case"] == "h2o":
            gate("6.7.1 energy", a, -5.768641651774 * 27.211386245988, 0.005)
            gate("6.7.1 O x", forces[0], 0.175295563850, 0.005)
            gate("6.7.1 H2 y", forces[7], -0.096212437395, 0.005)
    if len(values) == 3 * n and not pin["temperature_K"]:
        return
    occ = values[3 * n : 3 * n + len(pin["occupations"])]
    charges = values[3 * n + len(occ) : -3]
    trace, ts, residual = values[-3:]
    for key, vector in (("occupations", occ), ("charges", charges)):
        for i, (x, y) in enumerate(zip(vector, pin[key], strict=True)):
            gate(f"{key} {i}", x, y, 1e-5)
    ne = round(sum(pin["occupations"]))
    gate("count", sum(occ), ne, 1e-9)
    gate("trace", trace, ne, 1e-9)
    gate("SCC", residual, 0, 1e-11)
    if not math.isfinite(ts) or ts < 0 or (pin["temperature_K"] >= 10000 and ts == 0):
        raise ValueError("invalid TS")


if __name__ == "__main__":
    pins = [
        json.loads(line)
        for line in Path(__file__)
        .with_name("thermal-pins.jsonl")
        .read_text()
        .splitlines()
    ]
    if not pins:
        raise ValueError("empty thermal pin archive")
    if sys.argv[1] == "-":
        output = sys.stdin
    else:
        pins = [p for p in pins if p["temperature_K"] == 0]
        lines = []
        for p in pins:
            lines.append(f"{len(p['Z'])} {p['temperature_K']}")
            for i, z in enumerate(p["Z"]):
                lines.append(" ".join(map(str, [z, *p["xyz_A"][3 * i : 3 * i + 3]])))
        output = subprocess.check_output(
            [sys.argv[1]], input="\n".join(lines) + "\n", text=True
        ).splitlines()
    for pin, row in zip(
        pins, (r for r in output if r.startswith("GFN1 ")), strict=True
    ):
        check(pin, row)
        print(pin["program"], pin["case"], pin["temperature_K"], "passed")
