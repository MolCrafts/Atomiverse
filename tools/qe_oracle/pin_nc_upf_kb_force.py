"""Capture one completed high-verbosity QE 7.6 Si2 calculation, offline."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

RY_BOHR3_TO_EV_ANG3 = 0.5 * 27.211386245988 * 1.8897261245650618**3
FORCE_LIMIT = 1e-4


def number(token):
    value = float(token.upper().replace("D", "E"))
    if not math.isfinite(value):
        raise ValueError("nonfinite QE observable")
    return value


def parse(text):
    lines = text.splitlines()
    evidence = {}

    def require(pattern):
        matches = [(index, match) for index, line in enumerate(lines)
                   if (match := re.search(pattern, line))]
        if len(matches) != 1:
            raise ValueError(f"expected one QE record: {pattern}")
        index, match = matches[0]
        evidence[index + 1] = lines[index]
        return index, match

    require(r"Program PWSCF\s+v\.\s*7\.6\s")
    require(r"convergence has been achieved")
    require(r"JOB DONE\.")
    energy = number(require(r"^!\s+total energy\s*=\s*(\S+)\s+Ry")[1][1])
    entropy = number(require(r"smearing contrib\.\s*\(-TS\)\s*=\s*(\S+)\s+Ry")[1][1])
    if entropy >= -1e-5:
        raise ValueError("missing nontrivial smearing energy")

    def force_block(header):
        start, _ = require(header)
        values = []
        for index in range(start + 1, len(lines)):
            line = lines[index].strip()
            if not line and not values:
                continue
            if not line.startswith("atom"):
                break
            row = re.fullmatch(r"atom\s+(\d+)\s+type\s+1\s+force\s*=\s*(.*)", line)
            if not row or int(row[1]) != len(values) // 3 + 1 or len(row[2].split()) != 3:
                raise ValueError("invalid or unordered QE force row")
            values.extend(number(token) / 2 for token in row[2].split())
            evidence[index + 1] = lines[index]
        if len(values) != 6:
            raise ValueError(f"incomplete Si2 force block: {header}")
        return values

    forces = force_block(r"Forces acting on atoms \(cartesian axes, Ry/au\):")
    kb = force_block(r"The non-local contrib\.\s+to forces")
    mean_free = [(first - second) / 2 for first, second in zip(kb[:3], kb[3:])]
    if not all(math.isfinite(value) and abs(value) > FORCE_LIMIT for value in kb + mean_free):
        raise ValueError("each KB and mean-free KB component must exceed the force gate")
    start, _ = require(r"total\s+stress\s+\(Ry/bohr\*\*3\)")
    tensor = []
    for index in range(start + 1, start + 4):
        if index >= len(lines) or len(lines[index].split()) != 6:
            raise ValueError("incomplete QE stress row")
        tensor.append([number(token) for token in lines[index].split()[:3]])
        evidence[index + 1] = lines[index]
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    return {
        "version": "7.6", "lines": dict(sorted(evidence.items())),
        "units": {"energy": "Ha including -TS", "forces": "Ha/Bohr", "kb": "Ha/Bohr",
                  "stress": "eV/Angstrom^3 compression positive xx yy zz xy xz yz"},
        "energy": energy / 2, "entropy_ry": entropy, "forces": forces, "kb": kb,
        "stress": [tensor[row][col] * RY_BOHR3_TO_EV_ANG3 for row, col in pairs],
        "omission_error_ha_bohr": max(map(abs, mean_free)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "upf", "output", "json"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = parse(args.output.read_text())
    result["command"] = f"/usr/local/bin/pw.x -in {args.input.name} > {args.output.name}"
    result["sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (args.input, args.upf, args.output)}
    archive = Path(__file__).resolve().parents[2] / "regressions/pw/nc-upf-kb-force/qe.json"
    expected = json.loads(archive.read_text())["sha256"]
    for name in ("input.in", "Si_lda_nc.upf"):
        if result["sha256"].get(name) != expected[name]:
            raise ValueError(f"{name} does not match the archived Si2 case")
    args.json.write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
