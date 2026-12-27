"""Replay methane against the raw xtb Hessian and both generations of pins."""

import json
from pathlib import Path

import molpy
import numpy as np

import atomiverse as av

HARTREE = 27.211386245988


def methane(pin):
    rows = [row.split() for row in pin["xyz_angstrom"]]
    atoms = molpy.Block()
    atoms.insert(
        "atomic_number", np.array([{"H": 1, "C": 6}[row[0]] for row in rows], np.uint32)
    )
    for key, values in zip("xyz", np.array([row[1:] for row in rows], float).T):
        atoms.insert(key, values.copy())
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(20.0)
    frame["atoms"] = atoms
    return frame


def check_matrix(matrix, reference):
    if matrix.shape != (15, 15) or not np.isfinite(matrix).all():
        raise ValueError("expected 225 finite Hessian entries")
    error = matrix - reference
    i, j = np.unravel_index(abs(error).argmax(), error.shape)
    pair = [f"{k // 3 + 1}{'xyz'[k % 3]}" for k in (i, j)]
    print("worst pair", pair, "signed error (eV/Å²)", error[i, j])
    print("max asymmetry (eV/Å²)", abs(matrix - matrix.T).max())
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-8, rtol=0)
    np.testing.assert_allclose(matrix[0, 0], 66.21350, atol=0.2, rtol=0)
    np.testing.assert_allclose(matrix, reference, atol=0.2, rtol=0)


if __name__ == "__main__":
    pin = json.loads(Path(__file__).with_name("xtb-6.8.0-hessian.jsonl").read_text())
    reference = np.array(pin["raw_Eh_bohr2"]) * HARTREE / 0.52917721092**2
    equilibrium = methane(pin)
    av.single_point(equilibrium, av.IPEA())
    energy = equilibrium.meta["energy"]
    print("xtb", pin["xtb"], "equilibrium energy (eV)", energy)
    for expected in (-4.670476737294, pin["energy_Eh"]):
        np.testing.assert_allclose(energy, expected * HARTREE, atol=0.05, rtol=0)

    driver = av.Hessian()
    driver.set_evaluator(av.IPEA())
    result = driver.run(equilibrium)
    modes = result.frequencies
    print("modes (cm⁻¹)", modes)
    if result.is_linear or result.n_imaginary or modes.shape != (9,):
        raise ValueError("expected nine real methane modes")
    if not np.isfinite(modes).all() or (modes <= 0).any():
        raise ValueError("expected positive finite frequencies")
    archived = [1541.68] * 3 + [1705.89] * 2 + [3548.78] + [3576.13] * 3
    for frequencies in (archived, pin["frequencies_cm1"]):
        np.testing.assert_allclose(modes, sorted(frequencies), atol=10, rtol=0)
    matrix = result.hessian
    check_matrix(matrix, reference)
    corrupted = matrix.copy()
    corrupted[0, 3] = corrupted[3, 0] = reference[0, 3] + 1
    with np.testing.assert_raises(AssertionError):
        check_matrix(corrupted, reference)
    print("symmetric off-diagonal corruption rejected")
