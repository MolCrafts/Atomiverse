"""Capture the simple-dftd3 backend of PySCF d3zero for isolated XYZ decks."""

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path


def pin(deck, atm=False):
    rows = deck.read_text().splitlines()
    atoms = int(rows[0])
    command = [
        "s-dftd3",
        str(deck.resolve()),
        "--zero",
        "pbe",
        "--grad",
        "gradient.txt",
        "--json",
        "result.json",
        "--noedisp",
    ]
    if atm:
        command.append("--atm")
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(
            command,
            cwd=work,
            check=True,
            stdout=subprocess.DEVNULL,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        result = json.loads((Path(work) / "result.json").read_text())
    gradient = result["gradient"]
    params = result["damping parameters"]
    if (
        result["version"] != "1.7.0"
        or params["damping"] != "zero"
        or params["s9"] != int(atm)
        or len(rows[2:]) != atoms
        or len(gradient) != atoms * 3
        or not all(math.isfinite(x) for x in [result["energy"], *gradient])
    ):
        raise ValueError(f"Unexpected D3 output for {deck}")
    return {
        "input": deck.name,
        "xyz_angstrom": rows[2:],
        "program": "s-dftd3",
        "version": result["version"],
        "parameters": params,
        "energy": result["energy"],
        "gradient": [gradient[i : i + 3] for i in range(0, len(gradient), 3)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = [pin(deck) for deck in sorted(args.inputs.glob("*.xyz"))]
    records.append(pin(args.inputs / "triangle.xyz", atm=True))
    args.output.write_text("".join(json.dumps(row) + "\n" for row in records))
