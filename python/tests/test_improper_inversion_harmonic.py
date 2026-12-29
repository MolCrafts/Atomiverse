"""Unsigned harmonic inversion with the first atom at the centre."""

from itertools import permutations, product
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, atom_style molecular,
# pair_style zero 4, improper_style inversion/harmonic, periodic 12-cube.
# Rows follow _CASES, with atom IDs and types one above the indices below.
# Run 0, thermo_modify norm no. Columns are pe, eimp, gather_atoms("f") in ID
# order, then compute pressure NULL improper times volume (xx yy zz xy xz yz).
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/improper_inversion_harmonic.npy")
_CASES = list(product((1, -1), permutations((1, 2, 3)), ("flat_target", "offset", "mixed")))


@pytest.mark.parametrize("index", range(len(_CASES)))
def test_evaluate_inversion(index):
    mirror, outer, mode = _CASES[index]
    legs = np.array([[0, 0, 0], [1.25, 0.375, -0.25], [-0.5, 1.125, 0.5], [0.25, -0.875, 0.75]])
    legs[:, 2] *= mirror
    xyz = (legs + np.array([11.75, 0.25, 11.625])) % 12
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
    atoms.insert("mass", np.ones(4))
    frame["atoms"] = atoms
    tuples = [(0, *outer)]
    if mode == "mixed":
        tuples.append((1, 0, 2, 3))
    impropers = molpy.Block()
    for key, values in zip("ijkl", np.array(tuples, dtype=np.uint64).T, strict=True):
        impropers.insert("atom" + key, values.copy())
    impropers.insert("type_id", np.arange(len(tuples), dtype=np.uint64))
    frame["impropers"] = impropers
    term = atv.potentials.improper.InversionHarmonic(
        K=[3.75, 1.625], omega0=np.deg2rad([0 if mode == "flat_target" else 17, 41])
    )
    atv.Evaluate(units="lj").set_evaluator(term).run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    stress = frame.meta["stress"]
    actual = np.r_[frame.meta["energy"], frame.meta["energy_improper"], forces.ravel(), stress]
    np.testing.assert_allclose(actual, _PINS[index], rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cross(legs, forces).sum(axis=0), 0, atol=1e-12)
    assert abs(sum(stress[:3])) < 1e-12
