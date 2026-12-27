"""Capture paired QE 7.6 TS records or check a public PW replay."""

import argparse
import json
import math
from pathlib import Path

from .pin_periodic_dispersion import (
    CORRECTION_LIMITS,
    compare,
    digest,
    load,
    number,
    parse,
)

GEOMETRIES = ("ref", "xplus", "xminus", "xyplus", "xyminus")
CASES = {f"{g}-{mode}" for g in GEOMETRIES for mode in ("ts", "off")}
SITE_LIMIT = 1e-5


def capture(args):
    upf = Path("regressions/pw/nlcc/Si.upf")
    pins = {}
    for name in sorted(CASES):
        deck = args.decks / (name + ".in")
        enabled = name.endswith("-ts")
        if enabled:
            twin = args.decks / (name[:-2] + "off.in")
            lines = deck.read_text().splitlines()
            if [
                s for s in lines if "vdw_corr=" not in s
            ] != twin.read_text().splitlines():
                raise ValueError(f"{name}: geometry or settings mismatch")
        hashes = {deck.name: digest(deck), upf.name: digest(upf)}
        records = []
        for mode in ("stock", "observed"):
            folder = args.runs / name / mode
            if (
                digest(folder / "case.in") != hashes[deck.name]
                or digest(folder / upf.name) != hashes[upf.name]
            ):
                raise ValueError(f"{name}: wrong inputs")
            output = folder / "case.out"
            hashes[mode] = digest(output)
            text = output.read_text()
            records.append(parse(text, 3))
        pin, observed = records
        observed.pop("lines")
        if observed != {k: v for k, v in pin.items() if k != "lines"}:
            raise ValueError(f"{name}: observer changed QE results")
        diagnostics = [line for line in text.splitlines() if line.startswith("TS_")]
        if enabled:
            if len(diagnostics) != 4:
                raise ValueError(f"{name}: missing observer records")
            volumes, ratios = [], []
            for i, line in enumerate(diagnostics[:3], 1):
                label, index, volume, free = line.split()
                v, v0 = number(volume), number(free)
                if label != "TS_SITE" or int(index) != i or min(v, v0) <= 0:
                    raise ValueError(f"{name}: invalid site record")
                volumes.append(v)
                ratios.append(v / v0)
            label, energy = diagnostics[-1].split()
            if (
                label != "TS_HA"
                or abs(2 * number(energy) - pin["dispersion_ry"]) > 5.1e-9
            ):
                raise ValueError(f"{name}: inconsistent dispersion")
            if max(volumes) - min(volumes) <= SITE_LIMIT * max(volumes):
                raise ValueError(f"{name}: equivalent sites")
            pin.update(
                volumes=volumes,
                ratios=ratios,
                ts_ha=number(energy),
                observer=diagnostics,
            )
        elif diagnostics or "dispersion_ry" in pin:
            raise ValueError(f"{name}: expected TS off")
        pins[name] = {"case": name, "version": "QE 7.6", "sha256": hashes, **pin}
    for plus, minus in (("xplus-ts", "xminus-ts"), ("xyplus-ts", "xyminus-ts")):
        if (
            pins[plus]["volumes"] == pins[minus]["volumes"]
            or pins[plus]["ts_ha"] == pins[minus]["ts_ha"]
        ):
            raise ValueError("no TS response")
    args.output.write_text(
        "".join(json.dumps(pin, allow_nan=False) + "\n" for pin in pins.values())
    )


def check(args):
    pins, native = load(args.pins), load(args.native)
    if pins.keys() != CASES or native.keys() != CASES:
        raise ValueError("incomplete TS replay")
    cpu = load(args.cpu) if args.cpu else None
    if cpu is not None and cpu.keys() != CASES:
        raise ValueError("incomplete CPU replay")
    report, passed = compare(native, pins)
    for row in report:
        name = row["case"]
        actual, ref = native[name], pins[name]
        for key in ("volumes", "ratios"):
            residuals = [
                abs(a / b - 1)
                for a, b in zip(actual[key], ref.get(key, []), strict=True)
            ]
            row[key] = max(residuals, default=0)
            row["passed"] &= all(r <= SITE_LIMIT for r in residuals)
        row["ts_ha"] = abs(actual["ts_ha"] - ref.get("ts_ha", 0))
        row["passed"] &= (
            math.isfinite(row["ts_ha"]) and row["ts_ha"] <= CORRECTION_LIMITS["energy"]
        )
        if cpu is not None:
            errors = row["cpu_relative"] = {}
            for key in ("energy", "forces", "stress", "ts_ha", "volumes", "ratios"):
                a, b = actual[key], cpu[name][key]
                if key in ("energy", "ts_ha"):
                    a, b = [a], [b]
                errors[key] = 0
                for x, y in zip(a, b, strict=True):
                    if not math.isfinite(x) or not math.isfinite(y) or (not y and x):
                        raise ValueError(f"{name}: invalid or mismatched zero in {key}")
                    if y:
                        errors[key] = max(errors[key], abs(x - y) / abs(y))
                row["passed"] &= errors[key] <= 1e-9
        passed &= row["passed"]
        print(json.dumps(row, allow_nan=False))
    raise SystemExit(not passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    collect = commands.add_parser("capture")
    for option in ("decks", "runs", "output"):
        collect.add_argument("--" + option, type=Path, required=True)
    collect.set_defaults(function=capture)
    replay = commands.add_parser("check")
    replay.add_argument("--pins", type=Path, required=True)
    replay.add_argument("--native", type=Path, required=True)
    replay.add_argument("--cpu", type=Path, help="also check FP64 component parity")
    replay.set_defaults(function=check)
    args = parser.parse_args()
    args.function(args)
