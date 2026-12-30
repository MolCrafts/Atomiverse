"""Spin-flip response beyond both dense crossovers."""

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import scf
from test_scf import _make_frame


@pytest.fixture(scope="module")
def oxygen_waters():
    # PySCF 2.15.1, triplet, Cartesian 6-31G, neutral, no symmetry or RI.
    # Coordinates below in Å times 1.8897261245650618 Bohr/Å. MINAO, full ERIs,
    # conv_tol=1e-11, conv_tol_grad=1e-10, CDIIS errors scaled by 1e5.
    # UHF e_tot and spin_square()[0], 19 * 27 = 513 forward pairs.
    frame = _make_frame(
        [8, 8, 8, 1, 1, 8, 1, 1],
        [15.999, 15.999, 15.999, 1.008, 1.008, 15.999, 1.008, 1.008],
        [
            (0, 0, 0),
            (0, 0, 1.2075),
            (3.2, 0.2, 0.3),
            (3.2, 0.9572, 0.8865),
            (3.2, -0.5572, 0.8865),
            (-3.1, 0.4, 0.8),
            (-3.1, 1.1572, 0.2135),
            (-3.1, -0.3572, 0.2135),
        ],
    )
    mf = atv.scf.UHF("6-31G", 19, 17, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, residual=1e-10)
    mf.calc_energy(frame)
    assert mf.converged()
    assert mf.energy() == pytest.approx(-301.5147454809419, abs=1e-7, rel=0)
    assert mf.spin_square() == pytest.approx(2.034177516285247, abs=1e-7, rel=0)
    return mf


# PySCF 2.15.1 orbitals and s8 int2e, ao2mo.incore.general(compact=False).
# A = gap - (ij|ab) separately for each direction, C = -(ib|aj) between them.
# Lowest eigh(A_F) and positive-norm eig([[A_F,C],[-C.T,-A_R]]) poles
# (Re > 1e-8, |Im| <= 1e-9 Ha), 27.211386245988 eV/Ha.
@pytest.mark.parametrize(
    "solver, expected",
    [
        (scf.SfTDA, [0.45754620196, 1.96849970179, 1.97011603685, 3.35472744236, 7.83774631314]),
        (scf.SfTDHF, [1.74360206795, 1.74516194130, 3.21142353639, 6.89950741163, 6.93734649637]),
    ],
)
def test_solve_low_roots(oxygen_waters, solver, expected):
    result = solver(oxygen_waters).solve(n_states=5)
    np.testing.assert_allclose(result.energy_ev, expected, atol=1e-5, rtol=0)
    assert result.channel == atv.scf.ExcitationChannel.triplet
    assert result.tda == (solver is scf.SfTDA)
    assert not result.alda
    np.testing.assert_array_equal(result.oscillator_strength, np.zeros(5))
    np.testing.assert_array_equal(result.transition_dipole_au, np.zeros((5, 3)))
    norms = result.residual_norm_ha
    assert norms.shape == (5,)
    assert np.all((norms >= 0) & (norms < 1e-9))
    norms.fill(np.nan)
    assert np.isfinite(result.residual_norm_ha).all()
    with pytest.raises(AttributeError):
        result.residual_norm_ha = norms
