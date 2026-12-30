"""Vertical singlet sticks from a fixed isolated sTDA-xTB reference."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs
from test_gil_release import _alkane_frame

pytestmark = needs("ATV_BUILD_SEMIEMPIRICAL")

# Grimme & Bannwarth (2016), parameter revisions 238db6c7 and 8d50f9f2.
# PySCF 2.15.1 int1e_ovlp/kin/r in projected Stewart STO-4G/3G bases,
# SciPy 1.18.1 eigh(gv), sqrtm and eigh(ev). Neutral closed shells in bohr,
# 0 K, two minimal passes and one extended pass. Full four-index projector
# contractions (inversion reduction for H2), 12/18/30 eV, 1e-4 Ha. Output columns
# molecule index in _XYZ, cutoff, primary, selected pair, shifted gap [eV],
# positive roots [eV], strengths (NaN pads root columns to pair count).
# At 12 eV water has 36 candidates, 11 promotions and 20 discarded secondaries.
_XYZ = {
    "HH": [[0, 0, -0.7], [0, 0, 0.7]],
    "OHH": [[0, 0, 0], [0, 1.43, 1.11], [0, -1.43, 1.11]],
    "COHH": [[0, 0, 0], [0, 0, 2.28], [1.77, 0, -1.11], [-1.77, 0, -1.11]],
    "NHHH": [[0, 0, 0.2], [1.75, 0, -0.5], [-0.9, 1.47, -0.54], [-0.89, -1.53, -0.52]],
}


def _frame(atoms="OHH", shift=0.0, *, bohr=None):
    numbers = {"H": 1, "C": 6, "N": 7, "O": 8}
    xyz = np.asarray(_XYZ[atoms] if bohr is None else bohr) * (1 / 1.8897261245650618) + shift
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.array([numbers[a] for a in atoms], dtype=np.uint32),
                **{axis: xyz[:, d].copy() for d, axis in enumerate("xyz")},
            }
        }
    )
    frame.meta["units_style"] = "electronic"
    return frame


@pytest.mark.parametrize("atoms", _XYZ)
@pytest.mark.parametrize("cut", [12.0, 18.0, 30.0])
def test_solve_projected_singlets(atoms, cut):
    data = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/stda_xtb.npy")
    rows = data[(data[:, 0] == list(_XYZ).index(atoms)) & (data[:, 1] == cut)]
    primary = int(rows[0, 2])
    pairs = rows[:, 3:5].astype(int)
    gaps = rows[:, 5]
    roots, strengths = rows[np.isfinite(rows[:, 6]), 6:].T
    method = atv.semiempirical.StdaXtb(_frame(atoms), energy_cutoff_ev=cut)
    sticks = method.solve(len(roots))
    assert sticks.n_primary == primary
    actual = list(zip(sticks.pair_occ, sticks.pair_virt, strict=True))
    if atoms == "HH":
        assert set(actual[1:3]) == {(0, 2), (0, 3)}
        actual[1:3] = sorted(actual[1:3])
    assert actual == list(map(tuple, pairs))
    np.testing.assert_allclose(sticks.gap_ev, gaps, atol=1e-6, rtol=0)
    np.testing.assert_allclose(sticks.energy_ev, roots, atol=1e-6, rtol=0)
    assert max(sticks.residual_ha) <= 1e-9
    f = sticks.oscillator_strength
    if atoms == "HH":
        f = [f[0], sum(f[1:3]), *f[3:]]
        strengths = [strengths[0], sum(strengths[1:3]), *strengths[3:]]
    np.testing.assert_allclose(f, strengths, atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match=r"insufficient positive roots|invalid number of states"):
        method.solve(len(roots) + 1)


@pytest.mark.parametrize("atoms,axis", [("HCCH", [-1.66, -0.60, 0.60, 1.66]), ("OCO", [-1.16, 0, 1.16])])
def test_solve_rotated_pi_orbitals(atoms, axis):
    # A rigid rotation preserves eigenvalues and squared transition dipole norms.
    # The third root probes pairs between two independently degenerate pi spaces.
    def sticks(direction):
        xyz = np.outer(axis, direction) / np.linalg.norm(direction)
        frame = _frame(atoms, bohr=xyz * 1.8897261245650618)
        return atv.semiempirical.StdaXtb(frame, 12.0).solve(3)

    axial = sticks([0, 0, 1])
    tilted = sticks([1, 2, 2])
    np.testing.assert_allclose(tilted.energy_ev, axial.energy_ev, atol=1e-6, rtol=0)
    np.testing.assert_allclose(tilted.oscillator_strength, axial.oscillator_strength, atol=1e-6, rtol=0)


def test_solve_skips_negative_modes():
    # Same PySCF 2.15.1 setup as above, SciPy 1.18.1 eigh(evx), 12 eV.
    # Stretched formaldehyde has a -3.82210045 eV mode before its first positive root.
    frame = _frame("COHH", bohr=[[0, 0, 0], [0.05, 0.33, 4], [1.77, 0, -1.11], [-1.77, 0.05, -1.11]])
    sticks = atv.semiempirical.StdaXtb(frame, 12.0).solve(1)
    np.testing.assert_allclose(sticks.energy_ev, [0.48151607468855], atol=1e-6, rtol=0)
    np.testing.assert_allclose(sticks.oscillator_strength, [0.069198540113126], atol=1e-6, rtol=0)


def test_constructor_excludes_high_energy_diffuse_orbitals():
    # The response window excludes shifted virtuals above 3 Ha, even for
    # extended chains whose diffuse basis contains very high energy modes.
    sticks = atv.semiempirical.StdaXtb(_alkane_frame(12), 12.0).solve(1)
    # C12H26 has (12 * 4 + 26) / 2 doubly occupied orbitals.
    assert max(sticks.pair_occ) < 37 <= min(sticks.pair_virt)
    assert sticks.residual_ha[0] <= 1e-9


def test_selection_parameters_are_read_only():
    default = atv.semiempirical.StdaXtb(_frame(), energy_cutoff_ev=12.0)
    assert default.energy_cutoff_ev == pytest.approx(12.0, rel=1e-15)
    assert default.pt_threshold_ha == 1e-4
    custom = atv.semiempirical.StdaXtb(_frame(), energy_cutoff_ev=18.5, pt_threshold_ha=2.5e-5)
    assert custom.energy_cutoff_ev == pytest.approx(18.5, rel=1e-15)
    assert custom.pt_threshold_ha == 2.5e-5
    with pytest.raises(AttributeError):
        custom.energy_cutoff_ev = 12.0
    with pytest.raises(AttributeError):
        custom.pt_threshold_ha = 0.0


def test_reference_preserves_frame_and_owns_geometry():
    frame = _frame()
    frame.meta["energy"] = 43.0
    before = {k: np.array(frame["atoms"][k]) for k in ("x", "y", "z", "atomic_number")}
    method = atv.semiempirical.StdaXtb(frame, 18.0)
    sticks = method.solve(3)
    assert frame.meta["energy"] == 43.0
    for k, values in before.items():
        np.testing.assert_array_equal(frame["atoms"][k], values)
    frame["atoms"]["y"] = np.zeros(3)
    np.testing.assert_allclose(method.solve(1).energy_ev, sticks.energy_ev[:1], atol=1e-10, rtol=0)
    moved = atv.semiempirical.StdaXtb(_frame(shift=[4.0, -7.0, 2.0]), 18.0).solve(3)
    np.testing.assert_allclose(moved.oscillator_strength, sticks.oscillator_strength, atol=1e-10, rtol=0)
    with pytest.raises(AttributeError):
        sticks.energy_ev = []
    with pytest.raises(ValueError, match="invalid number of states"):
        method.solve(0)


@pytest.mark.parametrize("cut,pt", [(0.0, 1e-4), (np.nan, 0.0), (12.0, -1.0), (12.0, np.inf), (0.01, 0.0), (6.0, 1e-4)])
def test_constructor_rejects_invalid_windows(cut, pt):
    with pytest.raises(ValueError, match=r"cutoff|window|primary"):
        atv.semiempirical.StdaXtb(_frame(), cut, pt)


@pytest.mark.parametrize(
    "column,values",
    [("atomic_number", [9, 1, 1]), ("atomic_number", [7, 1, 1]), ("y", [0.0, 0.0, 0.0]), ("x", [np.inf, 0.0, 0.0])],
)
def test_constructor_rejects_invalid_molecules(column, values):
    frame = _frame()
    frame["atoms"][column] = np.array(values, dtype=np.uint32 if column == "atomic_number" else float)
    with pytest.raises(ValueError, match=r"atomic_number|even number|coincident|finite"):
        atv.semiempirical.StdaXtb(frame, 18.0)
