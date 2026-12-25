"""Capture the simple-dftd3 backend of PySCF molecular D3 for isolated XYZ decks."""

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

BJ_PARAMETERS = {
    "pbe": (1, 0.7875, 0.4289, 4.4407),
    "wb97m": (1, 0.3908, 0.5660, 3.1280),
}


def pin(deck, atm=False, *, damping="zero", functional="pbe"):
    if damping == "bj" and atm:
        raise ValueError("BJ pins require ATM disabled")
    if damping == "zero" and functional != "pbe":
        raise ValueError("D3(0) pins require PBE")
    rows = deck.read_text().splitlines()
    atoms = int(rows[0])
    command = [
        "s-dftd3",
        str(deck.resolve()),
        f"--{damping}",
        functional,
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
        or params["damping"] != ("rational" if damping == "bj" else "zero")
        or (
            damping == "bj"
            and tuple(params[k] for k in ("s6", "s8", "a1", "a2"))
            != BJ_PARAMETERS[functional]
        )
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
    parser.add_argument("--damping", choices=("zero", "bj"), default="zero")
    parser.add_argument("--functional", choices=BJ_PARAMETERS, default="pbe")
    args = parser.parse_args()
    decks = sorted(args.inputs.glob("*.xyz"))
    if args.damping == "bj":
        decks.append(Path(__file__).parent / "inputs/molecular_d3_bj/pyscf_water.xyz")
    records = [
        pin(deck, damping=args.damping, functional=args.functional) for deck in decks
    ]
    if args.damping == "zero":
        records.append(pin(args.inputs / "triangle.xyz", atm=True))
    args.output.write_text("".join(json.dumps(row) + "\n" for row in records))
