"""Archive CP2K ENERGY_FORCE records for the five matched GPW decks."""

import argparse
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from benchmarks.periodic.adapters import (
    NUMBER,
    TRIPLE,
    _check_cp2k_quadrature,
    check_cp2k_grid_levels,
)


def capture(deck: Path) -> str:
    run = Path(mkdtemp(prefix=deck.stem + "-", dir=args.output))
    with (run / "stdout").open("w") as log:
        subprocess.run(
            [args.cp2k, "-i", deck.resolve()],
            cwd=run,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    out = (run / "stdout").read_text()
    version = re.search(r"CP2K\| version string:\s+(CP2K version \S+)", out)[1]
    if (
        "SCF run converged" not in out
        or "SCF run NOT converged" in out
        or "PROGRAM ENDED AT" not in out
    ):
        raise ValueError(f"Incomplete SCF in {run}")
    gap = deck.stem == "h2_gap"
    spin = deck.stem.startswith("h3")
    check_cp2k_grid_levels(out, [100 if gap else 400], 40)
    dims = re.findall(r"PW_GRID\| +Bounds .*Points: +(\d+)", out)
    if dims != (["40"] if gap else ["80"]) * 3:
        raise ValueError(f"Unexpected grid {dims} in {run}")
    points = [[1, 0, 0, -0.25]] if gap else [[2 / 3, 0, 0, -1 / 3], [1 / 3, 0, 0, 0]]
    _check_cp2k_quadrature(out, points, True)
    rows = re.findall(rf"^ FORCES\| +(\d+) +{TRIPLE} +{NUMBER} *$", out, re.MULTILINE)
    if [row[0] for row in rows] != (["1", "2", "3"] if spin else ["1", "2"]):
        raise ValueError(f"Missing ordered forces in {run}")
    lines = []
    for label in [
        "Electronic entropic energy"
        if "mp1" not in deck.stem
        else "Smearing free energy correction",
        "Fermi energy:",
        "ENERGY| Total FORCE_EVAL",
    ]:
        (line,) = [line for line in out.splitlines() if line.strip().startswith(label)]
        lines.append(line)
    lines.extend(
        line
        for line in out.splitlines()
        if line.startswith(" FORCES|") and re.match(r" FORCES\| +\d", line)
    )
    for k in range(1, len(points) + 1):
        for prefix in ["ALPHA ", "BETA "] if spin else [""]:
            title = f" MO| {prefix}EIGENVALUES AND OCCUPATION NUMBERS FOR K POINT {k}"
            block = out.split(title + "\n")[1].split(" MO| E(Fermi):")[0]
            orbitals = re.findall(r"^ MO\| +\d+ .*", block, re.MULTILINE)
            if len(orbitals) != (6 if spin else 4):
                raise ValueError(f"Incomplete spectrum in {run}")
            lines.extend([title, *orbitals, block.splitlines()[-1]])
    if spin:
        lines.append(
            [line for line in out.splitlines() if "# Total charge and spin" in line][-1]
        )
    return "\n".join(f"{version} {deck.stem} {line.strip()}" for line in lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cp2k", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    decks = sorted(args.inputs.glob("*.inp"))
    if not decks:
        parser.error("no CP2K decks")
    with ThreadPoolExecutor(max_workers=5) as pool:
        for record in pool.map(capture, decks):
            print(record)
