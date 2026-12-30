"""Ordered class-II bends through sixth order, including the quartic limit."""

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
# spans atoms i,i+1,i+2. Run 0 with thermo_modify norm no. Columns are pe,
# eangle, volume times pressure NULL angle (xx yy zz xy xz yz), then xyz
# forces by atom ID. Ignore the padded last triplet for a single bend.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_class2_p6.npy")
_A = (125, 2.1, -0.8, 1.4, -2.3, 3.7, -3.9, 1.2, 1.8, 2.7, -1.3, 0.95, 1.55)
_B = (62, 3.2, 0.7, -0.4, 1.6, 2.8, 1.9, 1.13, 1.41, -0.6, 2.2, 1.24, 0.87)
_BASE = [(11.15, 0.35, 11.80), (0.35, 11.55, 0.45), (1.40, 11.13, 1.81), (1.85, 0.48, 1.53)]
_PLANE = [(11.25, 1.25, 4.0), (0.25, 0.75, 4.0), (0.75, 2.25, 4.0)]
_CASES = [
    pytest.param(0, _BASE[:3], [_A], id="full"),
    pytest.param(1, _BASE, [_A, _B], id="shared"),
    pytest.param(2, _BASE, [_B, _A], id="swapped"),
    pytest.param(3, _PLANE, [_A], id="planar"),
    pytest.param(4, _BASE[:3], [(125, 0, 0, 0, -2.3, 0, 0, 1.2, 1.8, 0, 0, 0.95, 1.55)], id="fifth"),
    pytest.param(5, _BASE[:3], [(125, 0, 0, 0, 0, 3.7, 0, 1.2, 1.8, 0, 0, 0.95, 1.55)], id="sixth"),
    pytest.param(6, _BASE[:3], [(*_A[:4], 0, 0, *_A[6:])], id="quartic"),
]


@pytest.mark.parametrize("index,xyz,coeff", _CASES)
def test_evaluate_class2_bend(index, xyz, coeff):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, values in zip("xyz", np.array(xyz).T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    atoms.insert("mass", np.ones(len(xyz)))
    frame["atoms"] = atoms
    angles = molpy.Block()
    starts = np.arange(len(coeff), dtype=np.uint64)
    for offset, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, starts + offset)
    angles.insert("type_id", starts + 1)
    frame["angles"] = angles

    rows = []
    for type_id, (theta, k2, k3, k4, k5, k6, *couplings) in enumerate(coeff, 1):
        higher = {name: k for name, k in (("k5", k5), ("k6", k6)) if k}
        rows.append(atv.potentials.angle.Class2Coeff(type_id, np.deg2rad(theta), k2, k3, k4, *couplings, **higher))
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.angle.Class2(rows)).run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    actual = np.r_[frame.meta["energy"], frame.meta["energy_angle"], frame.meta["stress"], forces.ravel()]
    expected = _PINS[index, : actual.size]
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)
    np.testing.assert_array_equal(actual[expected == 0], 0.0)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)


def test_higher_coefficients_are_read_only():
    row = atv.potentials.angle.Class2Coeff(1, np.deg2rad(_A[0]), *_A[1:4], *_A[6:], k5=-2.3, k6=3.7)
    assert (row.k5, row.k6) == (-2.3, 3.7)
    for name in ("k5", "k6"):
        with pytest.raises(AttributeError):
            setattr(row, name, 0.0)
