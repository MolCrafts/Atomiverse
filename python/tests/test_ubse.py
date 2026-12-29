"""Spin-conserving screened neutral excitations on doublet cations."""

from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import scf
from test_scf import _make_frame

# PySCF 2.15.1. H_N+ in the geometry below, coordinates multiplied by
# 1.8897261245650618 for Bohr. STO-3G MINAO UHF, both thresholds 1e-11.
# UGWExactDF(def2-universal-jkfit), exact exchange, eta=.005, nonlinear
# direct RPA, no frozen orbitals. Each table begins with gw.mo_energy
# (alpha, beta), then BSE.full_diagonalization("u") * 27.211386245988
# (TDA, full). The first three also agree with kernel("u"), residue_thresh
# 1e-18, init_ntri=4, max_expand=3, max_vec=number of singles.
_REFERENCE = Path(__file__).resolve().parents[2] / "tests/data/reference"


def _cation(n, max_iter=300):
    xyz = [(3.0 * (i // 2), 0.0, (i % 2) * (1.10 if i < 2 else 0.74)) for i in range(n)]
    mf = atv.scf.UHF("STO-3G", n // 2, n // 2 - 1, charge=1, tol=1e-11, max_iter=max_iter)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-11)
    mf.calc_energy(_make_frame([1] * n, [1.008] * n, xyz))
    return mf


@pytest.mark.parametrize("n, total", [(6, -2.816546277954293), (8, -3.9329395970140872)])
@pytest.mark.parametrize("tda", [True, False])
def test_solve_spin_coupled_spectrum(n, total, tda):
    pin = np.load(_REFERENCE / f"ubse_h{n}.npy")
    mf = _cation(n)
    assert mf.converged()
    assert mf.energy() == pytest.approx(total, abs=1e-9)
    assert (mf.n_alpha, mf.n_beta) == (n // 2, n // 2 - 1)
    solver = atv.scf.UBSE(mf)
    del mf
    first = solver.solve(3, tda=tda)
    full = solver.solve(n * n // 2 - 1, tda=tda)
    del solver
    assert isinstance(full, scf.UBSEResult)
    assert full.tda is tda
    np.testing.assert_allclose(full.qp_energy_ha, pin[:, :n], rtol=0, atol=1e-7)
    expected = pin[0 if tda else 1, n:]
    np.testing.assert_allclose(full.energy_ev, expected, rtol=0, atol=1e-5)
    np.testing.assert_allclose(first.energy_ev, expected[:3], rtol=0, atol=1e-5)


def test_solve_rejects_stale_reference():
    mf = _cation(6)
    solver = atv.scf.UBSE(mf)
    mf.set_damping(0.2)
    with pytest.raises(RuntimeError, match="calc_energy"):
        solver.solve(1)


def test_solve_owns_results():
    result = atv.scf.UBSE(_cation(6)).solve(1)
    assert not result.tda
    for name in ("energy_ev", "qp_energy_ha"):
        values = getattr(result, name)
        saved = values.copy()
        values.fill(0.0)
        np.testing.assert_array_equal(getattr(result, name), saved)
        with pytest.raises(AttributeError):
            setattr(result, name, values)


def test_solve_rejects_invalid_reference_or_count():
    with pytest.raises(TypeError):
        atv.scf.UBSE(atv.scf.RHF("STO-3G"))
    with pytest.raises(RuntimeError, match="converge UHF"):
        atv.scf.UBSE(_cation(6, max_iter=1)).solve(1)
    solver = atv.scf.UBSE(_cation(6))
    for count in (-1, 0, 18):
        with pytest.raises(ValueError, match="n_states"):
            solver.solve(count)
