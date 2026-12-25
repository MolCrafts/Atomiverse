"""Capture a converged magnetic FD SCF deck with local GTH files."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from capture import parse, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("deck", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-projector", action="store_true")
    args = parser.parse_args()
    work = args.out
    work.mkdir(parents=True, exist_ok=False)
    files = [args.deck / "input.in", *sorted(args.deck.glob("*.gth"))]
    for source in files:
        shutil.copyfile(source, work / source.name)
    binary = args.binary.resolve()
    log = work / "qe.out"
    with log.open("w") as stream:
        subprocess.run([str(binary), "-in", "input.in"], cwd=work, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    text = log.read_text()
    data = parse(text)
    nat = int(re.search(r"\bnat\s*=\s*(\d+)", files[0].read_text()).group(1))
    if args.require_projector:
        block = re.findall(r"The non-local contrib\.\s+to forces\s*\n(.*?)\n\s*The ",
                           text, flags=re.DOTALL)
        if not block:
            raise ValueError("Missing QE nonlocal force decomposition")
        rows = [line.split("=")[1].split() for line in block[-1].splitlines()
                if "force =" in line]
        nonlocal_forces = [[float(value) / 2 for value in row] for row in rows]
        if (len(rows) != nat or any(len(row) != 3 for row in rows)
                or not any(abs(value) > 1e-4 for row in nonlocal_forces for value in row)):
            raise ValueError("Projector force does not resolve above the force gate")
        data["nonlocal_forces_ha_bohr"] = nonlocal_forces
    if not (data["converged"] and "v.7.6" in (data["engine"] or "")
            and data["spin_nontrivial"] and data["entropy_nontrivial"]
            and len(data["forces_ry_bohr"]) == nat and data.get("stress_voigt_ev_ang3")):
        raise ValueError("Incomplete or nonmagnetic QE 7.6 FD output")
    data.update(binary_sha256=sha(binary), output_sha256=sha(log),
                inputs_sha256={source.name: sha(work / source.name) for source in files},
                energy_ha=data["energy_ry"] / 2,
                forces_ha_bohr=[[value / 2 for value in row] for row in data["forces_ry_bohr"]])
    (work / "reference.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
