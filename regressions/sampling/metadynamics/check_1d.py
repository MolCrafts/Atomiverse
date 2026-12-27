"""Compare public MD replay output to the independent decimal pins."""

import json
import math
import subprocess
import sys
from itertools import groupby
from operator import itemgetter
from pathlib import Path


def check(rows, samples):
    previous = 0.0
    for row, sample in zip(rows, samples, strict=True):
        count, cv, bias, energy, *components = sample
        forces = components[:6]
        x, y, z = map(float, row["displacement"])
        fx, fy, fz = map(float, row["forces"][1])
        if count != row["count"]:
            raise AssertionError(("count", row, sample))
        if row["j"] == 1:
            previous = 0.0
        expected = [
            row["s"],
            row["bias"],
            row["bias"],
            *row["forces"][0],
            *row["forces"][1],
            x * fx,
            y * fy,
            z * fz,
            x * fy,
            x * fz,
            y * fz,
        ]
        actual = [cv, bias, energy, *components]
        if row["height"] != "0":
            expected.append(row["height"])
            actual.append(energy - previous)
        previous = energy
        for ref, value in zip(expected, actual, strict=True):
            target = float(ref)
            limit = 1e-10 * abs(target) if target else 1e-12
            if not math.isfinite(value) or abs(value - target) > limit:
                raise AssertionError((ref, value, row))
        if any(abs(x + y) > 1e-12 for x, y in zip(forces[:3], forces[3:], strict=True)):
            raise AssertionError(("net force", sample))


def read_pins():
    return [
        json.loads(line)
        for line in Path(__file__).with_name("pin_1d.jsonl").read_text().splitlines()
    ]


if __name__ == "__main__":
    pins = read_pins()
    deck = []
    for (gamma, pace), group in groupby(pins, itemgetter("gamma", "pace")):
        block = list(group)
        deck.append(f"{gamma} {pace} {len(block)}")
        deck.extend(" ".join(row["displacement"]) for row in block)
    result = subprocess.run(
        [sys.argv[1]],
        input="\n".join(deck) + "\n",
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    output = [
        list(map(float, line.split()[1:]))
        for line in result.stdout.splitlines()
        if line.startswith("sample ")
    ]
    check(pins, output)
    print(f"Passed {len(output)} samples")
