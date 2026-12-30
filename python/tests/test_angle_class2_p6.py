"""Ordered class-II bends through sixth order."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_CLASS2")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic 12-cube,
# atom_style angle, pair_style zero 3.5, angle_style class2/p6. Each tuple is
# theta0 (degrees), K2..K6, bb M b1 b2, ba N1 N2 a1 a2. Type i (one-based)
# spans atoms i,i+1,i+2 (types _A, _B). Run 0 with thermo_modify norm no. Columns are pe,
# eangle, volume times pressure NULL angle (xx yy zz xy xz yz), then xyz
# forces by atom ID.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_class2_p6.npy")[1]
_A = (125, 2.1, -0.8, 1.4, -2.3, 3.7, -3.9, 1.2, 1.8, 2.7, -1.3, 0.95, 1.55)
_B = (62, 3.2, 0.7, -0.4, 1.6, 2.8, 1.9, 1.13, 1.41, -0.6, 2.2, 1.24, 0.87)
_XYZ = [(11.15, 0.35, 11.80), (0.35, 11.55, 0.45), (1.40, 11.13, 1.81), (1.85, 0.48, 1.53)]


def test_evaluate_class2_bend():
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, values in zip("xyz", np.array(_XYZ).T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
    atoms.insert("mass", np.ones(4))
    frame["atoms"] = atoms
    angles = molpy.Block()
    starts = np.arange(2, dtype=np.uint64)
    for offset, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, starts + offset)
    angles.insert("type_id", starts + 1)
    frame["angles"] = angles

    rows = []
    for type_id, (theta, k2, k3, k4, k5, k6, *couplings) in enumerate((_A, _B), 1):
        rows.append(atv.potentials.angle.Class2Coeff(type_id, np.deg2rad(theta), k2, k3, k4, *couplings, k5=k5, k6=k6))
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.angle.Class2(rows)).run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    actual = np.r_[frame.meta["energy"], frame.meta["energy_angle"], frame.meta["stress"], forces.ravel()]
    np.testing.assert_allclose(actual, _PINS, rtol=1e-8, atol=0)


def test_higher_coefficients_are_read_only():
    row = atv.potentials.angle.Class2Coeff(1, np.deg2rad(_A[0]), *_A[1:4], *_A[6:], k5=-2.3, k6=3.7)
    assert (row.k5, row.k6) == (-2.3, 3.7)
    for name in ("k5", "k6"):
        with pytest.raises(AttributeError):
            setattr(row, name, 0.0)
