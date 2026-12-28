"""Emit neutral, isolated GFN2-xTB pins from the tblite Python API."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from tblite import library
from tblite.interface import Calculator

Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}
SETTINGS = {"guess": 0, "temperature": 0.0, "accuracy": 0.0005, "max-iter": 250}


def calculator(numbers, xyz, messages):
    calc = Calculator(
        "GFN2-xTB", numbers, xyz, charge=0, uhf=0, color=False, logger=messages.append
    )
    for key, value in SETTINGS.items():
        calc.set(key, value)
    return calc


def pin(case, atoms, xyz_A):
    numbers = np.array([Z[s] for s in atoms])
    xyz = np.asarray(xyz_A) * 1.8897261245650618
    n = len(numbers)
    if not n or xyz.shape != (n, 3) or not np.isfinite(xyz).all():
        raise ValueError(f"{case}: invalid coordinates")
    messages = []
    result = calculator(numbers, xyz, messages).singlepoint()
    return record(case, atoms, numbers, xyz, result, messages)


def record(case, atoms, numbers, xyz, result, messages):
    n = len(numbers)
    cycles = re.findall(r"^\s*(\d+)\s+-?\d+\.\d+", "\n".join(messages), re.MULTILINE)
    if not cycles or len(cycles) != int(cycles[-1]):
        raise ValueError("invalid tblite SCC history")
    occ = result.get("orbital-occupations")
    charges = result.get("charges")
    gradient = result.get("gradient")
    if (
        charges.shape != (n,)
        or gradient.shape != xyz.shape
        or not abs(charges.sum()) <= n * 1e-8
        or len(occ) != np.where(numbers == 1, 1, 4).sum()
        or not np.isin(occ, [0, 2]).all()
        or occ.sum() != np.where(numbers == 1, 1, numbers - 2).sum()
    ):
        raise ValueError(f"{case}: invalid charges, gradient or occupations")
    return {
        "case": case,
        "tblite": ".".join(map(str, library.get_version())),
        "method": "GFN2-xTB",
        "charge": 0,
        "uhf": 0,
        "settings": SETTINGS,
        "iterations": len(cycles),
        "orbitals": len(occ),
        "occupations": occ.tolist(),
        "atoms": list(atoms),
        "xyz_bohr": xyz.tolist(),
        "energy_Eh": float(result.get("energy")),
        "charges_e": charges.tolist(),
        "gradient_Eh_bohr": gradient.tolist(),
    }


if __name__ == "__main__":
    for line in Path(sys.argv[1]).read_text().splitlines():
        print(json.dumps(pin(**json.loads(line)), allow_nan=False), flush=True)
