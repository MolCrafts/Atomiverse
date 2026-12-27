"""Print one neutral closed-shell xtb GFN2 pin per XYZ directory (JSON Lines)."""

import json
import math
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def pin(case, accuracy=0.01, etemp=None):
    xyz = (case / "mol.xyz").read_text()
    command = [
        "xtb",
        "mol.xyz",
        "--gfn",
        "2",
        "--chrg",
        "0",
        "--uhf",
        "0",
        "--acc",
        str(accuracy),
        "--grad",
        "--norestart",
        "--json",
    ]
    if etemp is not None:
        command.extend(["--etemp", str(etemp), "--iterations", "250"])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "mol.xyz").write_text(xyz)
        out = subprocess.check_output(command, cwd=tmp, text=True)
        data = json.loads((root / "xtbout.json").read_text())
        grad = (root / "gradient").read_text().splitlines()

    version = re.search(r"xtb version (\S+)", out)
    cycles = re.search(r"convergence criteria satisfied after (\d+) iterations", out)
    energy = re.search(r"TOTAL ENERGY\s+(\S+) Eh", out)
    if not (version and cycles and energy and "for GFN2-xTB:" in out):
        raise ValueError(f"{case}: missing converged GFN2 output")
    lines = xyz.splitlines()
    n = int(lines[0])
    atoms = [line.split() for line in lines[2:]]
    coords = [line.split() for line in grad[2 : 2 + n]]
    gradient = [list(map(float, line.split())) for line in grad[2 + n : -1]]
    charges = data["partial charges"]
    occ = data["fractional occupation"]
    if (
        n <= 0
        or len(atoms) != n
        or len(charges) != n
        or not abs(sum(charges)) <= n * 1e-8
        or len(gradient) != n
        or grad[0] != "$grad"
        or grad[-1] != "$end"
        or any(len(g) != 3 for g in gradient)
        or data["number of unpaired electrons"] != 0
        or len(occ) != data["number of molecular orbitals"]
        or sum(occ) != data["number of electrons"]
        or any(x not in (0, 2) for x in occ)
    ):
        raise ValueError(
            f"{case}: invalid charges, gradient or non-closed-shell occupations"
        )
    for atom, coord in zip(atoms, coords, strict=True):
        if (
            len(coord) != 4
            or coord[3] != atom[0]
            or not all(
                math.isclose(
                    float(x) * 1.8897261245650618, float(y), rel_tol=1e-7, abs_tol=1e-10
                )
                for x, y in zip(atom[1:], coord[:3], strict=True)
            )
        ):
            raise ValueError(f"{case}: gradient geometry mismatch")
    settings = {}
    if etemp is not None:
        settings = {
            "etemp_K": etemp,
            "max_iterations": 250,
            "electrons": data["number of electrons"],
            "orbitals": len(occ),
            "doubly_occupied": occ.count(2),
            "empty": occ.count(0),
        }
        for label, expected in (
            ("accuracy", accuracy),
            ("electronic temp.", etemp),
            ("max. iterations", settings["max_iterations"]),
        ):
            match = re.search(r":\s+" + re.escape(label) + r"\s+(\S+)", out)
            if not match or float(match[1]) != expected:
                raise ValueError(f"{case}: xtb did not use {label} {expected}")
        for key, label in (("scf_tol_Eh", "SCF"), ("wf_tol_e", "wf.")):
            match = re.search(re.escape(label) + r" convergence\s+(\S+)", out)
            if not match:
                raise ValueError(f"{case}: missing {label} threshold")
            settings[key] = float(match[1])
    return {
        **settings,
        "case": case.name,
        "xtb": version[1],
        "accuracy": accuracy,
        "iterations": int(cycles[1]),
        "energy_Eh": float(energy[1]),
        "atoms": [a[0] for a in atoms],
        "xyz_bohr": [list(map(float, c[:3])) for c in coords],
        "charges_e": charges,
        "gradient_Eh_bohr": gradient,
    }


if __name__ == "__main__":
    with ThreadPoolExecutor() as pool:
        for result in pool.map(pin, map(Path, sys.argv[1:])):
            print(json.dumps(result, allow_nan=False))
