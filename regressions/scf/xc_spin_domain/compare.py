"""Compare offline spin_probe stdout against both LibXC experiments."""

import json
import math
import sys
from pathlib import Path

case = Path(__file__).parent
pins = {}
for line in (case / "libxc.jsonl").read_text().splitlines():
    row = json.loads(line)
    key = row["mode"], row["point"], row["id"]
    if (
        key in pins
        or row["libxc"] != "7.2.2"
        or len(row["output"]) != 6
        or not all(map(math.isfinite, row["output"]))
    ):
        raise ValueError(key)
    pins[key] = row
if len(pins) != 224:
    raise ValueError("incomplete pin set")

policy = sys.argv[1:] or ["analytic"]
if policy not in (["analytic"], ["native"]) or sys.stdin.readline().split() != [
    "policy",
    *policy,
]:
    raise ValueError("unexpected policy")
native = policy == ["native"]
deck = (case / "points.tsv").read_text().splitlines()
width = {line.split()[0]: 12 for line in deck}
if len(width) != 56 or len(deck) != 56:
    raise ValueError("invalid point deck")
width.update(signed=5, kink=5, raw=2)

results = {}
for line in sys.stdin:
    name, *values = line.split()
    if name in results or len(values) != width[name]:
        raise ValueError(name)
    results[name] = list(map(float, values))
    if not all(map(math.isfinite, results[name])):
        raise ValueError(name)
if results.keys() != width.keys():
    raise ValueError("missing records")


def disagreements(labels, actual, expected):
    return [
        label
        for label, got, ref in zip(labels, actual, expected, strict=True)
        if not math.isclose(got, ref, rel_tol=1e-12, abs_tol=1e-12 if ref else 0)
    ]


failed = False
channels = ["energy", "va", "vb", "saa", "sab", "sbb"]
for mode in ("default", "adjusted"):
    errors = 0
    dense_cases = {
        "flat_dense",
        "flat_dense_swap",
        "gradient_dense",
        "gradient_dense_swap",
        "minority_dense",
        "minority_dense_swap",
    }
    dense_errors = set()
    points = {}
    for line in deck:
        name, *fields = line.split()
        inputs = list(map(float, fields))
        x, c = (pins[mode, name, k] for k in (101, 130))
        if not x["input"] == c["input"] == inputs:
            raise ValueError(name)
        total = [a + b for a, b in zip(x["output"], c["output"], strict=True)]
        total[0] *= sum(inputs[:2])
        points[name] = total
        observed = results[name]
        mismatch = disagreements(channels, observed[:6], total)
        exchange = x["output"].copy()
        exchange[0] *= sum(inputs[:2])
        dx = disagreements(channels, observed[6:], exchange)
        if mismatch or (dx and not native):
            errors += 1
            if name in dense_cases:
                dense_errors.add(name)
            print(mode, name, "total", mismatch, "exchange", dx)
    print(mode, errors, "of", len(points), "points disagree")
    failed |= errors - len(dense_errors) != (38 if native else 0)
    failed |= dense_errors != (dense_cases if native else set())

    for field in ("signed", "kink"):
        # Work per volume along constant and cosine directions in each spin.
        expected = [0.0] * 5
        for i in range(8):
            phase = math.pi * i / 4
            d = -math.pi * math.sin(phase)
            g = 0.004 * d if field == "signed" else 0
            f, va, _, _, sab, sbb = points[f"wave_{i}" if field == "signed" else "flat"]
            expected[0] += f / 8
            expected[1] += va / 8
            # va is pi-periodic, so its work against cos vanishes.
            expected[2] += sab * g * d / 8
            expected[4] += 2 * sbb * g * d / 8
        mismatch = disagreements(
            ["f", "a0", "a1", "b0", "b1"], results[field], expected
        )
        print(mode, field, expected, "disagreements", mismatch)
        failed |= bool(mismatch)

    # A constant projected beta at zero has zero inactive tangent. In the
    # unprojected energy the density factor instead contributes epsilon_c.
    tangent = pins[mode, "flat", 130]["output"][0]
    potential, slope = results["raw"]
    print(mode, "raw beta operator", potential, "slope", slope, "reference", tangent)
    failed |= math.isclose(
        potential, tangent, abs_tol=1e-12, rel_tol=1e-12
    ) or not math.isclose(slope, tangent, abs_tol=1e-12, rel_tol=1e-12)

sys.exit(int(failed))
