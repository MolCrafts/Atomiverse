"""Replay the strict RHF chain pins via independent public energy and force calls."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse import scf

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from benchmarks.scf.hf import BOHR_IN_ANGSTROM, HARTREE_IN_EV


def check(case, method):
    numbers, positions = zip(*case["atoms_angstrom"], strict=True)
    waters = case["waters"]
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(max(40.0, 4.0 * waters + 20))
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    atoms.insert("mass", np.tile([15.999, 1.008, 1.008], waters))
    for axis, column in zip("xyz", np.array(positions).T, strict=True):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms
    results = {"waters": waters, "method": method.__name__, "pyscf": case["pyscf"]}
    passed = True
    for operation in ("run", "forces"):
        rhf = method(
            "STO-3G", charge=case["charge"], tol=case["tol"], max_iter=case["max_cycle"]
        )
        rhf.level_shift = case["level_shift"]
        if method is scf.RHF:
            rhf.init_guess = case["guess"]
            rhf.conv_tol_grad = case["commutator_tol"]
            rhf.conv_tol_dm = case["density_tol"]
        value = getattr(rhf, operation)(frame)
        error = abs(rhf.energy() - case["energy_ha"])
        results[operation] = {
            "converged": rhf.converged(),
            "cycles": rhf.iterations(),
            "energy_ha": rhf.energy(),
            "error_ha": error,
        }
        passed &= rhf.converged() and error <= min(1e-8, abs(case["energy_ha"]) * 1e-9)
        if operation == "forces":
            expected = np.asarray(case["forces_au"])
            actual = np.asarray(value) * (BOHR_IN_ANGSTROM / HARTREE_IN_EV)
            if actual.shape != expected.shape or not np.isfinite(actual).all():
                raise ValueError("Expected finite forces for every atom and axis")
            # Reflection in y fixes every O. Reflection about the midpoint
            # fixes all atoms of the central monomer in an odd chain.
            zero = np.zeros_like(expected, dtype=bool)
            zero[::3, 1] = True
            if waters % 2:
                center = 3 * (waters // 2)
                zero[center : center + 3, 0] = True
            diff = abs(actual - expected)
            relative = diff[~zero] / abs(expected[~zero])
            results.update(
                max_abs_au=diff.max(),
                max_relative=relative.max(),
                symmetry_differences_au=(actual - expected)[zero].tolist(),
            )
            passed &= diff.max() <= 1e-6 and relative.max() <= 1e-9
    print(json.dumps({**results, "passed": bool(passed)}, allow_nan=False), flush=True)
    return passed


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["cpu"], ["cuda"]):
        sys.exit("usage: check.py [cpu|cuda]")
    method = scf.CudaRHF if sys.argv[1:] == ["cuda"] else scf.RHF
    records = Path(__file__).with_name("pyscf.jsonl").read_text().splitlines()
    outcomes = [check(json.loads(line), method) for line in records]
    sys.exit(0 if all(outcomes) else 1)
