"""Signed periodic helix torsions through the public evaluators."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, molecular, periodic cube,
# pair_style zero 3.5, dihedral_style helix, type t+1 on atoms t+1 through t+4.
# run 0, thermo_modify norm no. Each row is pe, edihed, volume * compute pressure
# NULL dihedral (xx yy zz xy xz yz), gather_atoms f by ID, padded to five sites.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/dihedral_helix.npy")
_XYZ = np.array(
    [(11.15, 0.35, 11.80), (0.35, 11.55, 0.45), (1.40, 11.13, 1.81), (1.85, 0.48, 1.53), (2.94, 1.06, 0.61)]
)
_A = (0.73, -0.28, 0.41)
_B = (-0.32, 0.57, -0.19)
_ROWS = [[(1, 0, 0)], [(0, 1, 0)], [(0, 0, 1)], [_A], [(0, 0, 0)], [_A, _B], [_B, _A]]
_CASES = [((_XYZ[: len(rows) + 3] * [1, 1, sign]) % 12, rows, 12.0) for sign in (1, -1) for rows in _ROWS]
_CASES += [
    (np.array([(5.0, 6, 5), (5, 5, 5), (6, 5, 5), (6, 6, 5 + dz)]), [_A], 12.0) for dz in (0, 5e-6, -5e-6, 2e-5, -2e-5)
]
# Near pi in the polymer melt. Keep the full box length for the bond across x.
_BOX = 38.7798244205739
_MELT = np.array(
    [
        (37.87767094334532, 13.29727779578428, 22.764128411705876),
        (0.09956098695164145, 13.107650724411084, 23.005260764868634),
        (1.2297143463630857, 13.11599552043846, 22.89067600883994),
        (2.45951548661395, 13.104335495067156, 22.80207774925935),
    ]
)
_CASES += [
    ((_MELT * [1, 1, sign]) % _BOX, [row], _BOX) for sign in (1, -1) for row in (_B, (1, 0, 0), (0, 1, 0), (0, 0, 1))
]


def _evaluate(driver, xyz, order, md, box=12.0):
    n = len(order)
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(box)
    atoms = molpy.Block()
    for axis, key in enumerate("xyz"):
        atoms.insert(key, xyz[order, axis].copy())
    atoms.insert("mass", np.ones(n))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint64))
    atoms.insert("tag", (order + 1).astype(np.int32))
    frame["atoms"] = atoms
    block = molpy.Block()
    ids = np.arange(n - 3, dtype=np.uint32)
    for axis, key in enumerate("ijkl"):
        block.insert("atom" + key, np.argsort(order)[ids + axis].astype(np.uint32))
    block.insert("type_id", ids)
    frame["dihedrals"] = block
    if md:
        driver.run(frame, 0)
    else:
        driver.run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    forces = forces[np.argsort(frame["atoms"]["tag"])]
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)
    return np.r_[frame.meta["energy"], frame.meta["energy_dihedral"], frame.meta["stress"], forces.ravel()]


@pytest.mark.parametrize("md", [False, True])
@pytest.mark.parametrize("case", range(len(_CASES)))
def test_run_matches_helix_pin(case, md):
    xyz, rows, box = _CASES[case]
    driver = (atv.md.MD if md else atv.Evaluate)(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.dihedral.Helix(*zip(*rows, strict=True)))
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
    for order in (np.arange(len(xyz)), np.arange(len(xyz))[::-1]):
        actual = _evaluate(driver, xyz, order, md, box)
        expected = _PINS[case, : len(actual)]
        zero = expected == 0
        np.testing.assert_allclose(actual[zero], 0, atol=1e-12)
        np.testing.assert_allclose(actual[~zero], expected[~zero], rtol=1e-8, atol=0)


def test_constructor_preserves_signed_coefficients():
    term = atv.potentials.dihedral.Helix(A=[-1], B=[2], C=[-3])
    assert (term.A, term.B, term.C) == ([-1], [2], [-3])
    with pytest.raises(AttributeError):
        term.A = [0]
    with pytest.raises(ValueError, match="non-finite"):
        atv.potentials.dihedral.Helix([1], [np.nan], [3])


def test_run_superposes_harmonics_and_distinguishes_reflection():
    def result(row, sign):
        driver = atv.Evaluate(device="cpu", units="lj")
        driver.set_evaluator(atv.potentials.dihedral.Helix(*([value] for value in row)))
        xyz = np.array([[5.0, 6, 5], [5, 5, 5], [6, 5, 5], [6, 5, 5 + sign]])
        return _evaluate(driver, xyz, np.arange(4), False)

    positive = result(_A, 1)
    components = [result(row, 1) for row in np.eye(3)]
    np.testing.assert_allclose(positive, np.dot(_A, components), rtol=1e-12, atol=1e-12)
    assert positive[0] - result(_A, -1)[0] == pytest.approx(-np.sqrt(2) * _A[2], abs=1e-12)
