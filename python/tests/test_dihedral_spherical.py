"""Spherical torsion energies, angular gradients and physical virials."""

import gc
from math import radians
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic 12^3,
# pair_style zero 4, dihedral_style spherical. Consecutive quadruplets,
# dihedral_coeff type N followed by the terms below (shifts in degrees).
# run 0, thermo_modify norm no. Columns are pe, edihed, gather_atoms f in
# tag order padded to 5 atoms, then compute reduce sum of xu*fx ... yu*fz
# (compute property/atom xu yu zu). The raw dihedral pressure tally uses
# j-i for the first arm, changing W by 2 (j-i) outer F_i per quadruplet.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/dihedral_spherical.npy")
_XYZ = np.array(
    [[11.15, 0.35, 11.80], [12.35, -0.45, 12.45], [13.40, -0.87, 13.81], [13.85, 0.48, 13.53], [15.06, 0.81, 14.27]]
)
_A = (1.7, 2, 31, 0.8, 1, 73, 1.2, 3, -19, -0.4)
_B = (-0.63, 1.25, -41, 1.3, 2.5, 14, -0.2, 1, 83, 0.7)
_C = (0.45, 0, 0, 2, 1, 42, 0.6, 0, 0, 2)
_CASES = [
    ("coupled", _XYZ[:4], [[_A, _B]]),
    ("reflected", _XYZ[:4] * [1, 1, -1] + [0, 0, 24], [[_A, _B]]),
    ("mixed", _XYZ, [[_A, _B], [_C, _A]]),
    ("constant", _XYZ[:4], [[(0.7, 0, 0, 2, 0, 0, 2, 0, 0, 2)]]),
    ("phi", _XYZ[:4], [[(*_A[:4], 0, 0, 2, 0, 0, 2)]]),
    ("alpha", _XYZ[:4], [[(1.7, 0, 0, 2, *_A[4:7], 0, 0, 2)]]),
    ("beta", _XYZ[:4], [[(1.7, 0, 0, 2, 0, 0, 2, *_A[7:])]]),
    ("planar", np.array([[1.0, 2, 1], [1.0, 1, 1], [2.0, 1, 1], [2.0, 2, 1]]), [[_A, _B]]),
]


def _term(coeff):
    values = list(coeff)
    values[2::3] = map(radians, values[2::3])
    return atv.potentials.dihedral.SphericalTerm(*values)


def _frame(xyz):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12] * 3)
    atoms = molpy.Block()
    n = len(xyz)
    for axis, col in zip("xyz", (xyz % 12).T, strict=True):
        atoms.insert(axis, col.copy())
    atoms.insert("mass", np.ones(n))
    atoms.insert("tag", np.arange(7, 7 + 3 * n, 3, dtype=np.int32))
    frame["atoms"] = atoms
    torsions = molpy.Block()
    for i, axis in enumerate("ijkl"):
        torsions.insert("atom" + axis, np.arange(i, i + n - 3, dtype=np.uint32))
    torsions.insert("type_id", np.arange(n - 3, dtype=np.uint32))
    frame["dihedrals"] = torsions
    return frame


@pytest.mark.parametrize("index", range(len(_CASES)), ids=[case[0] for case in _CASES])
@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_run_spherical(index, driver_type):
    name, xyz, rows = _CASES[index]
    frame = _frame(xyz)
    driver = driver_type(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.dihedral.Spherical([[_term(t) for t in row] for row in rows]))
    gc.collect()
    if driver_type is atv.md.MD:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.run(frame, 0)
    else:
        driver.run(frame)
    atoms = frame["atoms"]
    forces = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    stress = np.asarray(frame.meta["stress"])
    actual = np.r_[frame.meta["energy"], frame.meta["energy_dihedral"], forces.ravel(), stress]
    pin = _PINS[index]
    expected = np.r_[pin[: 2 + 3 * len(xyz)], pin[-6:]]
    nonzero = expected != 0
    np.testing.assert_allclose(actual[nonzero], expected[nonzero], rtol=1e-8, atol=0)
    np.testing.assert_allclose(actual[~nonzero], 0, atol=1e-12)
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cross(xyz - xyz[1], forces).sum(axis=0), 0, atol=1e-12)
    assert abs(stress[:3].sum()) < 1e-12
    if name == "coupled":
        # Same deck, pe after rotating one endpoint by ±1e-5 radians
        # around each unit axis, holding the other two angles fixed.
        i, j, k, last = xyz
        axes = [k - j, np.cross(k - j, i - j), np.cross(j - k, last - k)]
        energies = [
            (-2.593082058512037, -2.593108983849714),
            (-2.5930711326390874, -2.593119910188242),
            (-2.5930144695193804, -2.593176572164365),
        ]
        for axis, end, arm, (minus, plus) in zip(axes, [3, 0, 3], [last - k, i - j, last - k], energies, strict=True):
            motion = np.cross(axis / np.linalg.norm(axis), arm)
            slope = -forces[end] @ motion
            reference = -pin[2 + 3 * end : 5 + 3 * end] @ motion
            assert slope == pytest.approx(reference, rel=1e-8, abs=0)
            assert slope == pytest.approx((plus - minus) / 2e-5, rel=1e-8, abs=0)


def test_read_only_terms():
    term = _term(_B)
    style = atv.potentials.dihedral.Spherical([[], [term]])
    with pytest.raises(AttributeError):
        term.K = 1
    style.terms[1].clear()
    assert style.terms[1][0].K == 1.25
    assert style.terms[1][0].a == radians(-41)
    with pytest.raises(AttributeError):
        style.terms = []


@pytest.mark.parametrize("index", range(10))
def test_reject_nonfinite(index):
    coeff = list(_A)
    coeff[index] = np.nan
    with pytest.raises(ValueError, match="finite"):
        atv.potentials.dihedral.Spherical([[_term(coeff)]])


def test_reject_empty_referenced_row():
    term = atv.potentials.dihedral.Spherical([[], [_term(_A)]])
    with pytest.raises(RuntimeError, match="dihedral type"):
        atv.Evaluate(device="cpu", units="lj").set_evaluator(term).run(_frame(_XYZ[:4]))
