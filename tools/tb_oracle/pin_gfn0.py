"""Extract versioned GFN0 energy, Hamiltonian EEQ charges and gradients offline."""

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def pin(case):
    charge = 1 if case.name == "nh4_gfn0_grad" else 0
    cmd = [
        "xtb",
        "mol.xyz",
        "--gfn",
        "0",
        "--chrg",
        str(charge),
        "--uhf",
        "0",
        "--acc",
        "1.0",
        "--grad",
        "--json",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        xyz = Path(shutil.copy(case / "mol.xyz", tmp)).read_text().splitlines()
        out = subprocess.run(
            cmd, cwd=tmp, check=True, stdout=subprocess.PIPE, text=True
        ).stdout
        data = json.loads((Path(tmp) / "xtbout.json").read_text())
        grad = (Path(tmp) / "gradient").read_text().splitlines()

    version = re.search(r"xtb version (\d+\.\d+\.\d+)", out)
    if not version or "for GFN0-xTB:" not in out:
        raise ValueError(f"{case}: expected versioned GFN0-xTB output")
    n = int(xyz[0])
    atoms = [line.split()[0] for line in xyz[2:]]
    coords = [line.split() for line in grad[2 : 2 + n]]
    gradients = [line.split() for line in grad[2 + n : -1]]
    charges = data["partial charges"]
    occupations = data["fractional occupation"]
    if (
        n <= 0
        or len(atoms) != n
        or len(charges) != n
        or len(gradients) != n
        or grad[0] != "$grad"
        or grad[-1] != "$end"
        or [row[3] for row in coords] != atoms
        or any(len(row) != 3 for row in gradients)
        or abs(sum(charges) - charge) > n * 1e-8
        or data["number of unpaired electrons"] != 0
        or len(occupations) != data["number of molecular orbitals"]
        or sum(occupations) != data["number of electrons"]
        or any(x not in (0, 2) for x in occupations)
    ):
        raise ValueError(f"{case}: invalid closed-shell gradient or charges")

    labels = [
        "TOTAL ENERGY",
        "H0 energy",
        "repulsion energy",
        "electrostat energy",
        "dispersion energy",
        "short-range corr.",
        "electronic temp.",
    ]
    lines = [
        next(line.strip() for line in out.splitlines() if label in line)
        for label in labels
    ]
    values = [line.split(label)[1].split()[0] for label, line in zip(labels, lines)]
    numbers = [
        *values,
        *charges,
        *(x for row in gradients for x in row),
        *(x for row in coords for x in row[:3]),
    ]
    if not all(math.isfinite(float(x)) for x in numbers):
        raise ValueError(f"{case}: nonfinite output")

    header = f"xtb {version[1]} {case.name}"
    rows = [header, f"{n} {charge} {values[0]}"]
    for atom, q, g in zip(atoms, charges, gradients):
        rows.append(f"{atom} {q:.8f} {' '.join(g)}")
    rows.extend([" ".join(cmd), *lines])
    (case / f"xtb-{version[1]}.pin").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: pin_gfn0.py CASE_DIR ...")
    with ThreadPoolExecutor() as pool:
        list(pool.map(pin, map(Path, sys.argv[1:])))
