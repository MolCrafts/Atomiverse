"""Selected spin-conserving LSDA response on Cartesian STO-3G doublets."""

from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import scf
from test_scf import _make_frame

# PySCF 2.15.1 UKS, charge +1, spin 1, MINAO, LDA_X,LDA_C_VWN,
# unpruned Treutler 99 x 770, original Becke with Bragg radii, no density
# pruning, SCF thresholds below. Gather both axes of uhf.get_ab before
# diagonalizing sqrt(D)(A+B)sqrt(D), residual < 1e-9 Ha. Columns give
# omega * 27.211386245988 and 2 omega |(X+Y)^T r|^2 / 3, in ascending
# order for CVS, 5-20 eV, beta only, and all pairs for each geometry.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/uks_core_window.npy")


@pytest.fixture(scope="module", params=["formaldehyde", "water"])
def reference(request):
    if request.param == "formaldehyde":
        frame = _make_frame(
            [6, 8, 1, 1], [12.0, 16.0, 1.0, 1.0], [[0, 0, 0], [0, 0, 1.21], [0.94, 0, -0.59], [-0.95, 0.03, -0.58]]
        )
        na, nb = 8, 7
        ranges = (0, 9, 27, 28, 95)
        upper = 4.831883738083801
    else:
        frame = _make_frame(
            [8, 1, 1], [16.0, 1.0, 1.0], [[0.05, 0.02, 0.11], [0.03, 0.8, -0.47], [-0.06, -0.72, -0.51]]
        )
        na, nb = 5, 4
        ranges = (95, 100, 108, 109, 131)
        upper = 4.480633414931065
    mf = atv.scf.UKS("STO-3G", na, nb, "LSDA", charge=1, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-9)
    mf.set_grid(99, 770)
    mf.calc_energy(frame)
    assert mf.converged()
    assert mf.occupations_alpha.sum() == na
    assert mf.occupations_beta.sum() == nb
    return mf, ranges, upper


@pytest.mark.parametrize("binding", [scf.TDDFT, scf.UKSTDDFT])
@pytest.mark.parametrize("case", ["core", "window", "beta", "all"])
def test_projected_roots(reference, binding, case):
    mf, ranges, upper = reference
    before = mf.energy()
    td = binding(mf)
    index = ("core", "window", "beta", "all").index(case)
    pin = _PINS[ranges[index] : ranges[index + 1]]
    n = len(pin)
    if case == "core":
        result = td.cvs(n, 1, channel=scf.ExcitationChannel.triplet)
    else:
        lo, hi = {"window": (5.0, 20.0), "beta": (0.0, upper), "all": (0.0, 1000.0)}[case]
        result = td.rew(n, lo, hi)
    assert result.channel == scf.ExcitationChannel.singlet
    assert result.alda and not result.tda
    np.testing.assert_allclose(result.energy_ev, pin[:, 0], atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.oscillator_strength, pin[:, 1], atol=1e-6, rtol=0)
    assert mf.energy() == before
    x, y = result.x, result.y
    if case == "core":
        for block in (*x, *y):
            assert not block[:, 1:].any()
    if case == "beta":
        assert not x[0].any() and not y[0].any()
    forward, backward = (np.hstack([block.reshape(n, -1) for block in pair]) for pair in (x, y))
    np.testing.assert_allclose(forward @ forward.T - backward @ backward.T, np.eye(n), atol=1e-9, rtol=0)
    if case == "all":
        full = td.solve(n)
        np.testing.assert_allclose(result.energy_ev, full.energy_ev, atol=1e-10, rtol=0)
        # Sum outer products over degenerate spaces to remove phases and rotations.
        for block in np.split(np.arange(n), np.flatnonzero(np.diff(pin[:, 0]) > 1e-7) + 1):
            mu = result.transition_dipole_au[block]
            expected = full.transition_dipole_au[block]
            np.testing.assert_allclose(mu.T @ mu, expected.T @ expected, atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                result.oscillator_strength[block].sum(), full.oscillator_strength[block].sum(), atol=1e-10, rtol=0
            )


def test_invalid_selections(reference):
    mf, _, upper = reference
    td = atv.scf.TDDFT(mf)
    for count in [0, int(mf.occupations_beta.sum()) + 1]:
        with pytest.raises(ValueError, match="n_core"):
            td.cvs(1, count)
    for count in [0, 2]:
        with pytest.raises(ValueError, match="n_states"):
            td.rew(count, 0, upper)
    with pytest.raises(ValueError, match="no transitions"):
        td.rew(1, 0, 0)
    for bounds in [(1, 0), (np.nan, 0), (0, np.inf)]:
        with pytest.raises(ValueError, match="finite"):
            td.rew(1, *bounds)
