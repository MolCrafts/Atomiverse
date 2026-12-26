"""Run restricted mio-1-1 Casida decks and emit DFTB+ tagged roots as JSON Lines."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

HA_EV = 27.211386245988  # CODATA 2018, tools/tb_oracle/README.md


def tagged(text, key):
    match = re.search(rf"^{key} *:real:(\d+):([\d,]+)\n((?:[ \t].*\n)+)", text, re.M)
    if not match:
        raise ValueError(f"Missing real tag {key}")
    shape = tuple(map(int, match[2].split(",")))
    values = list(map(float, match[3].split()))
    if (
        len(shape) != int(match[1])
        or math.prod(shape) != len(values)
        or not all(map(math.isfinite, values))
    ):
        raise ValueError(f"Invalid {key} dimensions or values")
    return shape, values


def pin(args, case, channel):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        geo = (case / "geo.gen").read_text()
        (work / "geo.gen").write_text(geo)
        hashes = {}
        for a, b in itertools.product(geo.splitlines()[1].split(), repeat=2):
            sk = (args.sk_dir / f"{a}-{b}.skf").resolve(strict=True)
            hashes[sk.name] = hashlib.sha256(sk.read_bytes()).hexdigest()
            (work / sk.name).symlink_to(sk)
        deck = (case / "dftb_in.hsd").read_text()
        if channel == "singlet":
            deck = re.sub(r"  SpinConstants = \{.*?\n  \}\n", "", deck, flags=re.S)
            deck = deck.replace("Symmetry = Triplet", "Symmetry = Singlet")
        deck = deck.replace("NrOfExcitations = 2", f"NrOfExcitations = {args.roots}")
        (work / "dftb_in.hsd").write_text(deck)
        run = subprocess.run(
            [args.dftbplus],
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if (
            run.returncode
            or "Stratmann converged" not in run.stdout
            or "SCC converged" not in (work / "detailed.out").read_text()
        ):
            raise RuntimeError(run.stdout)
        version = next(
            line.strip("| ")
            for line in run.stdout.splitlines()
            if "DFTB+ release" in line
        )
        tags = (work / "results.tag").read_text()
        shape, squared = tagged(tags, "exc_energies_sqr")
        osc_shape, strengths = tagged(tags, "exc_oscillator")
        if osc_shape != shape:
            raise ValueError("Oscillator strength count differs from root count")
        lines = [
            line.split()
            for line in (work / "EXC.DAT").read_text().splitlines()
            if "->" in line
        ]
        if len(lines) != args.roots or any(
            row[-1] != channel[0].upper() for row in lines
        ):
            raise ValueError("EXC.DAT count or spin mismatch")
        if shape != (args.roots,) or min(squared) <= 0 or squared != sorted(squared):
            raise ValueError("Expected resolved positive ascending squared roots")
        energies = [math.sqrt(x) * HA_EV for x in squared]
        if any(abs(float(row[0]) - e) > 0.00051 for row, e in zip(lines, energies)):
            raise ValueError("EXC.DAT root ordering disagrees with results.tag")
        return dict(
            version=version,
            deck=case.name,
            channel=channel,
            sha256=hashes,
            squared_ha2=squared,
            energy_ev=energies,
            oscillator_strength=strengths,
            eigenvalues_ha=tagged(tags, "eigenvalues")[1],
            charges_e=tagged(tags, "gross_atomic_charges")[1],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dftbplus", default="dftb+")
    parser.add_argument("--sk-dir", type=Path, required=True)
    parser.add_argument("--case", type=Path, action="append", required=True)
    parser.add_argument(
        "--channels",
        choices=["singlet", "triplet"],
        nargs="+",
        default=["singlet", "triplet"],
    )
    parser.add_argument("--roots", type=int, default=2)
    args = parser.parse_args()
    for case, channel in itertools.product(args.case, args.channels):
        print(json.dumps(pin(args, case, channel)), flush=True)
