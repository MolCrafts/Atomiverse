"""Real canonical spinor MP2 energies in Hartree."""

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _make_frame

skip_module_unless("ATV_BUILD_HF")

TRIANGLE = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.5, np.sqrt(3.0) / 2, 0.0)]
LINE = [(0.0, 0.0, 0.0), (0.74, 0.0, 0.0), (2.8, 0.0, 0.0)]


# PySCF 2.15.1 GHF + mp.GMP2.kernel(with_t2=False), neutral H3, spin=1,
# STO-3G, coordinates above in Å, no symmetry, 1e-12 Ha / 1e-10 gradient.
# Core charge with local moments rotated by 120 or 0 degrees per AO. Average
# the triangular guess charge over cyclic permutations to remove dependence
# on the choice of degenerate core eigenvector. The columns are mf.e_tot,
# mp.e_corr and mp.e_tot [Ha]. Linear UHF(2,1) + UMP2 and its GHF conversion
# also agree on all three energies within 1e-8 Ha.
@pytest.mark.parametrize(
    "xyz,angle,expected",
    [
        (TRIANGLE, 2 * np.pi / 3, [-1.3404403435411953, -0.00917622888107391, -1.3496165724222693]),
        (LINE, 0.0, [-1.5817318488156902, -0.013098062187764896, -1.5948299110034552]),
    ],
)
def test_calc_energy(xyz, angle, expected):
    frame = _make_frame([1] * 3, [1.008] * 3, xyz)
    mf = atv.scf.GHF("STO-3G", 3, max_iter=2500, spin_rotation=angle)
    mf.set_damping(0.0)
    mf.set_diis(8, start=0)
    mf.set_convergence(1e-12, residual=1e-10)
    result = atv.scf.MP2(mf).calc_energy(frame)
    assert mf.converged()
    np.testing.assert_allclose([mf.energy(), result.e_corr, result.e_tot], expected, atol=1e-8, rtol=0)
    assert result.e_corr_os == result.e_corr_ss == result.e_corr_singles == 0.0
    assert not result.ri and result.frozen == 0
    assert frame.meta["energy"] == pytest.approx(result.e_tot * 27.211386245988, abs=1e-11, rel=0)
    ab = mf.spin_density_block()
    if angle:
        z = mf.spin_density_block("alpha", "alpha") - mf.spin_density_block("beta", "beta")
        moments = np.stack([2 * ab.diagonal(), z.diagonal()])
        assert np.linalg.svd(moments, compute_uv=False)[1] > 1e-3
    else:
        assert np.linalg.norm(ab) < 1e-8
        uhf = atv.scf.UHF("STO-3G", 2, 1, tol=1e-12)
        uhf.set_convergence(1e-12, residual=1e-10)
        u = atv.scf.UMP2(uhf).calc_energy(frame)
        np.testing.assert_allclose([uhf.energy(), u.e_corr, u.e_tot], expected, atol=1e-8, rtol=0)


def test_calc_energy_refreshes_reference_and_converts_frame_total():
    mf = atv.scf.GHF("STO-3G", 3, spin_rotation=0.0)
    method = atv.scf.GMP2(mf)
    frame = _make_frame([1] * 3, [1.008] * 3, LINE)
    frame.meta["units_style"] = "real"
    original = method.calc_energy(frame)
    assert frame.meta["energy"] == pytest.approx(original.e_tot * 27.211386245988 * 23.060547830619, abs=1e-8, rel=0)
    moved = _make_frame([1] * 3, [1.008] * 3, [*LINE[:2], (2.6, 0.0, 0.0)])
    changed = method.calc_energy(moved)
    assert abs(changed.e_corr - original.e_corr) > 1e-7
    assert changed.e_tot == pytest.approx(mf.energy() + changed.e_corr, abs=1e-12, rel=0)
    assert method.calc_energy(frame).e_tot == pytest.approx(original.e_tot, abs=1e-10, rel=0)


def test_gmp2_controls():
    method = atv.scf.GMP2(atv.scf.GHF("STO-3G", 3))
    with pytest.raises(ValueError, match="all electrons"):
        method.set_frozen(1)
    with pytest.raises(ValueError, match="spin scaling"):
        method.set_spin_scaling(1.0, 0.0)
    assert method.frozen == 0 and method.os_scale == method.ss_scale == 1.0
