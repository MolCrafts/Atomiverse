"""Relaxed moving-grid LSDA energy curvature in atom-major order."""

import re

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _make_frame

skip_module_unless("ATV_BUILD_HF")

# PySCF 2.15.1 UKS, neutral Cartesian STO-3G, MINAO, LDA_X,LDA_C_VWN.
# Level 3 Treutler, original Becke with Treutler radii, NWChem pruning,
# small_rho_cutoff=0, conv_tol=1e-11 and conv_tol_grad=1e-10. Raw columns
# of (grad.uks with grid_response=True at +/-0.001 Bohr) / 0.002,
# seeded with the central density. OH retains the reflection eigenstate
# (occupied beta pi in plane) using a 0.2 Ha virtual shift and canonicalization within each subspace.
# Halving the step changed every entry by <6e-7 Ha/Bohr². Every displaced
# occupied subspace had minimum singular overlap >0.99 with its reference.
_OH = [
    [0.33556890092756, 0.38625774376411, 0.0000000000000, -0.33556890092823, -0.38625774376533, -2.2204460492503e-13],
    [
        0.38625774376555,
        0.33556890092701,
        -6.6613381477509e-13,
        -0.38625774376544,
        -0.33556890092801,
        1.1102230246252e-12,
    ],
    [
        -9.6863628274427e-15,
        9.1601744439846e-15,
        -0.050711922909354,
        4.1440909412446e-15,
        -1.3403299264238e-14,
        0.050711922909326,
    ],
    [
        -0.33556890092901,
        -0.38625774376588,
        5.5511151231258e-13,
        0.33556890092845,
        0.38625774376611,
        3.3306690738755e-13,
    ],
    [
        -0.38625774376544,
        -0.33556890092901,
        1.1102230246252e-13,
        0.38625774376666,
        0.33556890092967,
        -1.1102230246252e-13,
    ],
    [
        9.6863628274430e-15,
        -9.1601744439845e-15,
        0.050711922909355,
        -4.1440909412444e-15,
        1.3403299264237e-14,
        -0.050711922909326,
    ],
]

_O2 = [
    [0.042639180817927, -0.17043590848487, 0.34137280435398, -0.042639180819037, 0.17043590848442, -0.34137280435131],
    [-0.17043584686105, 0.18477570479325, -0.51180135717166, 0.17043584686327, -0.18477570479236, 0.51180135717388],
    [0.34137204950557, -0.51180040273557, 0.95234147182932, -0.34137204950646, 0.51180040273469, -0.95234147182754],
    [-0.042639180820370, 0.17043590848376, -0.34137280435287, 0.042639180820370, -0.17043590848465, 0.34137280435109],
    [0.17043584685927, -0.18477570479281, 0.51180135717344, -0.17043584686460, 0.18477570479103, -0.51180135717077],
    [-0.34137204950468, 0.51180040273646, -0.95234147182577, 0.34137204950824, -0.51180040273469, 0.95234147182577],
]


@pytest.mark.parametrize(
    "z,na,nb,bond,axis,energy,s2,expected",
    [
        (1, 5, 4, 0.96966, [1.0, 1.0, 0.0], -74.07389697844809, 0.7509516526914095, _OH),
        (8, 9, 7, 1.2075, [2.0, -3.0, 6.0], -147.19381073495967, 2.0002018408523004, _O2),
    ],
)
def test_relaxed_hessian(z, na, nb, bond, axis, energy, s2, expected, capfd):
    xyz = np.array([np.zeros(3), np.asarray(axis) * bond / np.linalg.norm(axis)])
    frame = _make_frame([8, z], [15.999, 1.008 if z == 1 else 15.999], xyz)
    frame["atoms"].insert("fx", np.full(2, 3.0))
    mf = atv.scf.UKS("STO-3G", na, nb, "LSDA", max_iter=300)
    mf.set_init_guess("minao")
    mf.set_grid("Fine")
    mf.set_convergence(1e-11, 1e-9)
    if z == 1:
        mf.set_level_shift(0.2)
    h = atv.scf.Hessian(mf).run(frame) / (27.211386245988 * 1.8897261245650618**2)
    log = capfd.readouterr()
    assert len(re.findall("level_shift_ha=", log.out + log.err)) == 1
    assert mf.converged()
    assert mf.energy() == pytest.approx(energy, abs=1e-8, rel=0)
    assert mf.spin_square() == pytest.approx(s2, abs=1e-7, rel=0)
    assert frame.meta["energy"] == pytest.approx(mf.energy() * 27.211386245988)
    for key, values in zip("xyz", xyz.T, strict=True):
        np.testing.assert_array_equal(frame["atoms"][key], values)
    np.testing.assert_array_equal(frame["atoms"]["fx"], 3.0)
    np.testing.assert_allclose(h, expected, atol=2e-5, rtol=0)
    np.testing.assert_array_equal(h, h.T)
    np.testing.assert_allclose(h[:, :3] + h[:, 3:], 0.0, atol=1e-9, rtol=0)


def test_small_gap_requires_dense_workspace():
    axis = np.array([1.0, 1.0, 0.0])
    frame = _make_frame([8, 1], [15.999, 1.008], [np.zeros(3), axis * (0.96966 / np.sqrt(2))])
    ks = atv.scf.UKS("STO-3G", 5, 4, "LSDA", max_iter=300)
    ks.set_init_guess("minao")
    ks.set_grid("Fine")
    ks.set_convergence(1e-11, 1e-9)
    ks.set_level_shift(0.2)
    ks.set_max_memory_mb(0)
    # Five alpha and eight beta rotations need three 13 x 13 double matrices.
    with pytest.raises(RuntimeError, match=r"requires 4056(?:\.0+)? bytes"):
        atv.scf.Hessian(ks).run(frame)


@pytest.mark.parametrize("matrix_free", [False, True])
def test_fixed_grid_hessian(matrix_free):
    # PySCF 2.15.1 UKS Hessian.kernel, grid_response=False, O2 as above.
    axis = np.array([2.0, -3.0, 6.0])
    frame = _make_frame([8, 8], [15.999, 15.999], [np.zeros(3), axis * (1.2075 / 7)])
    ks = atv.scf.UKS("STO-3G", 9, 7, "LSDA", max_iter=200)
    ks.set_init_guess("minao")
    ks.set_convergence(1e-11, 1e-9)
    if matrix_free:
        ks.set_max_memory_mb(0)
    h = atv.scf.Hessian(ks, grid_response=False).run(frame) / (27.211386245988 * 1.8897261245650618**2)
    np.testing.assert_allclose(
        h[2],
        [0.34164770351, -0.51196422495, 0.95300803227, -0.34120708207, 0.51181163952, -0.95225400123],
        atol=2e-5,
        rtol=0,
    )


def test_fixed_grid_requires_analytic_response():
    frame = _make_frame([8, 8], [15.999, 15.999], [(0, 0, 0), (0, 0, 1.2075)])
    with pytest.raises(ValueError, match="analytic UKS LSDA"):
        atv.scf.Hessian(atv.scf.UKS("STO-3G", 9, 7, "PBE"), grid_response=False).run(frame)
