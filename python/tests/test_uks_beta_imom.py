"""Spin-resolved UKS frozen IMOM against PySCF 2.15.1."""

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _make_frame

skip_module_unless("ATV_BUILD_HF")


@pytest.fixture
def water():
    return _make_frame(
        [8, 1, 1],
        [15.999, 1.008, 1.008],
        [(0.05, 0.02, 0.11), (0.03, 0.80, -0.47), (-0.06, -0.72, -0.51)],
    )


def _uks(charge):
    method = atv.scf.UKS("STO-3G", 5, 5 - charge, "LSDA", charge=charge, max_iter=200)
    method.set_grid("Fine")
    method.set_init_guess("minao")
    method.set_damping(0.0)
    method.set_diis(8)
    method.set_convergence(1e-11, residual=1e-8)
    return method


# PySCF 2.15.1, water above in Å x 1.8897261245650618, Cartesian STO-3G,
# spin = charge, LDA_X,LDA_C_VWN, level 3, small_rho_cutoff = 0, MINAO
# without broken symmetry. DIIS(8) from cycle 1, no damping, 1e-11/1e-8.
# Ground kernel(), then mom_occ_(UKS, ground.mo_coeff, promoted_occ)
# with promoted dm0. Outputs are both kernel totals in Ha, gap in eV,
# diagonals of (S C_hp).T @ D_spin @ (S C_hp), and final mo_occ.
@pytest.mark.parametrize(
    "charge,spin,hole,ground,excited,gap,qh,qp,alpha,beta",
    [
        (
            1,
            "beta",
            3,
            -74.38004295148498,
            -74.29600744969397,
            2.286722497610509,
            0.0018613831966767288,
            0.9999999999957943,
            "1111100",
            "1110100",
        ),
        (
            1,
            "alpha",
            4,
            -74.38004295148498,
            -73.75926403841562,
            16.89225477689492,
            0.015909881437302924,
            0.9985485678800934,
            "1110110",
            "1111000",
        ),
        (
            0,
            "alpha",
            4,
            -74.7359909870463,
            -74.3306388745288,
            11.030192899341023,
            2.0916525003256864e-14,
            0.9999986338158745,
            "1111010",
            "1111100",
        ),
        (
            0,
            "beta",
            4,
            -74.7359909870463,
            -74.33063887452882,
            11.030192899340635,
            2.091659615913798e-14,
            0.9999986338158748,
            "1111100",
            "1111010",
        ),
    ],
)
def test_delta_scf_spin_root(water, charge, spin, hole, ground, excited, gap, qh, qp, alpha, beta):
    method = _uks(charge)
    result = method.delta_scf(water, hole, hole + 1, spin=spin)
    assert result.converged and result.ground_iterations > 0 and result.iterations > 0
    assert result.e_ground == pytest.approx(ground, abs=1e-8, rel=0)
    assert result.e_excited == pytest.approx(excited, abs=1e-8, rel=0)
    assert result.delta_e_ev == pytest.approx(gap, abs=1e-6, rel=0)
    assert water.meta["energy"] == pytest.approx(result.e_excited * 27.211386245988, abs=1e-9, rel=0)
    assert result.hole_character == pytest.approx(qh, abs=1e-7, rel=0)
    assert result.particle_character == pytest.approx(qp, abs=1e-7, rel=0)
    assert result.particle_character > result.hole_character
    np.testing.assert_array_equal(method.occupations_alpha, list(map(int, alpha)))
    np.testing.assert_array_equal(method.occupations_beta, list(map(int, beta)))


def test_delta_scf_invalidates_results_and_recovers(water):
    method = _uks(1)
    with pytest.raises(TypeError):
        method.delta_scf(water, 3, 4, "beta")
    method.delta_scf(water, 3, 4, spin="beta")
    alpha, beta = method.occupations_alpha, method.occupations_beta
    energy = water.meta["energy"]
    for spin, target, message in [("Beta", 4, "spin"), ("alpha", 4, "occupied"), ("beta", 99, "index out of range")]:
        with pytest.raises(ValueError, match=message):
            method.delta_scf(water, 3, target, spin=spin)
        assert water.meta["energy"] == energy
        with pytest.raises(RuntimeError, match="converged"):
            _ = method.occupations_alpha
        with pytest.raises(RuntimeError, match="converged"):
            _ = method.occupations_beta
    default = method.delta_scf(water, 4, 5)
    assert default.delta_e_ev == pytest.approx(16.89225477689492, abs=1e-6, rel=0)
    np.testing.assert_array_equal(alpha, [1, 1, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(beta, [1, 1, 1, 0, 1, 0, 0])
