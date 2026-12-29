"""Gaussian Hirshfeld charges from a sampled density, through the public SCF module."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs

pytestmark = needs("ATV_BUILD_HF")

BOHR = 1 / 1.8897261245650618  # Å
Z = np.array([1, 6, 8], dtype=np.uint32)
XYZ = np.array([[-3, 2, 1], [5, -4, 3], [1, 7, -5]]) * (BOHR / 8)
ORIGIN = np.array([-6, -5, -7]) * (BOHR / 8)
LENGTHS = np.array([2.5, 2.25, 2]) * BOHR
RHO = np.arange(1, 25, dtype=np.float64).reshape(2, 3, 4) / 10
RHO.setflags(write=False)
BETA = [0, 0.5, 0, 0, 0, 0, 1.25, 0, 2]

# F. L. Hirshfeld, Theor. Chim. Acta 44, 129 (1977), doi:10.1007/BF00549096.
# Python 3.12.3 Decimal (70 digits), direct stockholder fractions for the grid above:
# f_A = Z_A beta_A sqrt(beta_A) exp(-beta_A r_A²), q_A = Z_A - (15/32) sum(rho f_A / sum(f)).
CHARGES = np.array([-0.16255972825542155, 0.19747962679248608, 0.90258010146293547])


def _frame(numbers=Z, xyz=XYZ, units="electronic"):
    frame = molpy.Frame()
    if units is not None:
        frame.meta["units_style"] = units
    scale = 1e-10 if units == "si" else 1.0
    frame.box = molpy.Box.cube(20 * scale)
    atoms = molpy.Block()
    atoms.insert("atomic_number", numbers)
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column * scale)
    frame["atoms"] = atoms
    return frame


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1]])
def test_hirshfeld_charge_in_frame_order(order):
    frame = _frame(Z[order], XYZ[order])
    before = {key: np.array(frame["atoms"][key], copy=True) for key in frame["atoms"]}
    q = atv.scf.hirshfeld_charge(frame, RHO, ORIGIN, LENGTHS, beta=BETA)
    other = atv.scf.hirshfeld_charge(frame, np.zeros_like(RHO), ORIGIN, LENGTHS, BETA)
    assert q.shape == (3,) and q.dtype == np.float64
    assert not np.shares_memory(q, other)
    np.testing.assert_array_equal(other, Z[order])
    np.testing.assert_allclose(q, CHARGES[order], atol=1e-10, rtol=0)
    # 15 - (15/32) * (1 + ... + 24) / 10, with no renormalization.
    assert q.sum() == pytest.approx(0.9375, abs=1e-10, rel=0)
    assert frame.meta["units_style"] == "electronic"
    assert set(frame["atoms"].keys()) == set(before)
    for key, column in before.items():
        np.testing.assert_array_equal(frame["atoms"][key], column)


def test_hirshfeld_charge_preserves_sampled_electron_count_on_water():
    numbers = np.array([8, 1, 1], dtype=np.uint32)
    xyz = np.array([[0.05, 0.02, 0.11], [0.03, 0.80, -0.47], [-0.06, -0.72, -0.51]])
    lengths = np.array([4.0, 5.0, 6.0])  # bohr
    rho = np.arange(60, dtype=np.float64).reshape(3, 4, 5) / 400
    q = atv.scf.hirshfeld_charge(_frame(numbers, xyz), rho, -0.5 * lengths * BOHR, lengths * BOHR, BETA)
    # Stockholder fractions sum to one at each sample, even on a truncated grid.
    sampled = rho.sum() * np.prod(lengths / rho.shape)
    assert abs(numbers.sum() - q.sum() - sampled) <= 1e-10  # e


def test_hirshfeld_charge_uses_frame_units():
    q = atv.scf.hirshfeld_charge(_frame(units="si"), RHO, ORIGIN, LENGTHS, BETA)
    np.testing.assert_allclose(q / 1.602176634e-19, CHARGES, atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="units_style"):
        atv.scf.hirshfeld_charge(_frame(units=None), RHO, ORIGIN, LENGTHS, BETA)


def test_hirshfeld_charge_requires_species_exponents():
    frame = _frame()
    with pytest.raises(TypeError):
        atv.scf.hirshfeld_charge(frame, RHO, ORIGIN, LENGTHS)
    for last in ([], [0], [-1], [np.nan], [np.inf]):
        with pytest.raises(ValueError, match="beta"):
            atv.scf.hirshfeld_charge(frame, RHO, ORIGIN, LENGTHS, BETA[:-1] + last)


def test_hirshfeld_charge_rejects_invalid_grid():
    frame = _frame()
    for rho in (RHO[0], RHO.T, RHO.astype(np.float32)):
        with pytest.raises(TypeError):
            atv.scf.hirshfeld_charge(frame, rho, ORIGIN, LENGTHS, BETA)
    with pytest.raises(ValueError, match="dimensions"):
        atv.scf.hirshfeld_charge(frame, RHO[:0], ORIGIN, LENGTHS, BETA)
    for bad in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="density"):
            atv.scf.hirshfeld_charge(frame, np.full_like(RHO, bad), ORIGIN, LENGTHS, BETA)
        with pytest.raises(ValueError, match="bounds"):
            atv.scf.hirshfeld_charge(frame, RHO, ORIGIN, [1, bad, 1], BETA)
