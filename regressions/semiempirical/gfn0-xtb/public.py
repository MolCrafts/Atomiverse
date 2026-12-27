"""Replay the case directories listed in REFERENCE.md with public Python Evaluate."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np

import atomiverse as av

EV = 27.211386245988
BOHR = 0.52917726
Z = {"H": 1, "C": 6, "N": 7, "O": 8}


def replay(case):
    xyz = (case / "mol.xyz").read_text().splitlines()
    pin = (case / "xtb-6.8.0.pin").read_text().splitlines()
    if pin[0] != f"xtb 6.8.0 {case.name}":
        raise ValueError(f"{case}: wrong program, version or case")
    count, charge, energy = pin[1].split()
    n, charge = int(count), int(charge)
    positions = np.loadtxt(xyz[2:], dtype=str, ndmin=2)
    reference = np.loadtxt(pin[2 : n + 2], dtype=str, ndmin=2)
    if (
        n <= 0
        or int(xyz[0]) != n
        or positions.shape != (n, 4)
        or reference.shape != (n, 5)
        or not np.array_equal(positions[:, 0], reference[:, 0])
    ):
        raise ValueError(f"{case}: inconsistent atom rows")
    coords = positions[:, 1:].astype(float)
    charges = reference[:, 1].astype(float)
    forces = -reference[:, 2:].astype(float) * EV / BOHR
    if not np.isfinite(coords).all():
        raise ValueError(f"{case}: nonfinite coordinates")

    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert(
        "atomic_number", np.array([Z[s] for s in positions[:, 0]], dtype=np.uint32)
    )
    for axis, column in zip("xyz", coords.T):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms
    method = av.GFN0(charge=charge)
    driver = av.Evaluate(units="metal").set_evaluator(method)
    for enabled in (True, False):
        method.with_forces = enabled
        for shift in (0.025, 0.0):
            x = coords[:, 0].copy()
            x[0] += shift
            frame["atoms"]["x"] = x
            frame["atoms"]["charge"] = np.full(n, 42.0)
            driver.run(frame)
            result = frame.meta["energy"]
            q = np.asarray(frame["atoms"]["charge"])
            f = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
            if not np.isfinite([result, *q, *f.flat]).all():
                raise ValueError(f"{case}: nonfinite result")
            np.testing.assert_allclose(q.sum(), charge, atol=1e-10, rtol=0)
            np.testing.assert_allclose(f.sum(axis=0), 0, atol=1e-9, rtol=0)
            if shift:
                displaced = result
        if result == displaced:
            raise ValueError(f"{case}: energy unchanged after displacement")
        errors = {
            "energy_eV": abs(result - float(energy) * EV),
            "charge_e": float(np.max(np.abs(q - charges))),
            "force_eV_A": float(np.max(np.abs(f - (forces if enabled else 0)))),
        }
        print(json.dumps(dict(pin=pin[0], with_forces=enabled, errors=errors)))
        if not (
            errors["energy_eV"] <= 1e-3
            and errors["charge_e"] <= 1e-7
            and errors["force_eV_A"] <= (1e-4 if enabled else 0)
        ):
            raise ValueError(f"{case}: outside xTB tolerances")


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit("usage: public.py CASE_DIR ...")
    for path in sys.argv[1:]:
        replay(Path(path))
