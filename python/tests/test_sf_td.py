"""Spin-flip response of isolated triplet UHF determinants."""

from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import h2_frame, scf
from test_scf import _make_frame, _o2_frame

# PySCF 2.15.1, neutral Cartesian STO-3G, MINAO (breaksym=0), no symmetry,
# conv_tol=1e-11, conv_tol_grad=1e-10. UHF e_tot (Ha), spin_square()[0].
# O2 along z at 1.2075 Å, H2 along z at 0.74 Å, bent CH2 as below (Å).
# sf_td.npy holds energy_ev for spins +2, -2 in that order, from
# tdscf.ghf.get_ab(mf.to_ghf()) projected by orbspin onto majority -> minority
# F and reverse R. eigh(A_F) or eig([[A_F,B_FR],[B_RF,A_R]], diag(+I,-I))
# with Re w > 1e-8 Ha, |Im w| <= 1e-9 Ha, metric > 1e-10. 27.211386245988 eV/Ha.
# Maximum normalized residual < 1e-12 Ha. transition_dipole and oscillator_strength vanish.
_ROOTS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/sf_td.npy")


@pytest.mark.parametrize(
    "name, populations, energy, s2",
    [
        ("O2", (9, 7), -147.6339467854502, 2.003410857662126),
        ("CH2", (5, 3), -38.43389947068611, 2.0201757831451683),
        ("H2", (2, 0), -0.5307733570014574, 2.0),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("solver", [scf.SfTDA, scf.SfTDHF])
def test_solve_spectrum(solver, reverse, name, populations, energy, s2):
    if name == "CH2":
        frame = _make_frame([6, 1, 1], [12.011, 1.008, 1.008], [(0, 0, 0), (1, 0, 0.4), (-1, 0, 0.4)])
    else:
        frame = _o2_frame() if name == "O2" else h2_frame()
    counts = populations[::-1] if reverse else populations
    mf = atv.scf.UHF("STO-3G", *counts, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, residual=1e-10)
    mf.calc_energy(frame)
    assert mf.converged()
    assert (mf.n_alpha, mf.n_beta) == counts
    assert mf.energy() == pytest.approx(energy, abs=1e-7, rel=0)
    assert mf.spin_square() == pytest.approx(s2, abs=1e-7, rel=0)
    td = solver(mf)
    del mf
    expected = _ROOTS[f"{name}_{solver.__name__}"][int(reverse)]
    n = len(expected)
    first = td.solve(n_states=1)
    full = td.solve(n)
    if solver is scf.SfTDHF:
        with pytest.raises(RuntimeError, match="only"):
            td.solve(n + 1)
    del td
    assert isinstance(full, atv.scf.ExcitedStatesResult)
    assert full.tda == (solver is scf.SfTDA)
    assert not full.alda
    assert full.channel == atv.scf.ExcitationChannel.triplet
    np.testing.assert_allclose(first.energy_ev, expected[:1], rtol=0, atol=1e-5)
    np.testing.assert_allclose(full.energy_ev, expected, rtol=0, atol=1e-5)
    assert np.all(np.diff(full.energy_ev) >= 0)
    np.testing.assert_array_equal(full.oscillator_strength, np.zeros(n))
    np.testing.assert_array_equal(full.transition_dipole_au, np.zeros((n, 3)))
    for field in ("energy_ev", "oscillator_strength", "transition_dipole_au"):
        copy = getattr(full, field)
        copy.fill(np.nan)
        assert np.isfinite(getattr(full, field)).all()


@pytest.mark.parametrize("solver", [scf.SfTDA, scf.SfTDHF])
def test_solve_requires_converged_uhf(solver):
    with pytest.raises(TypeError):
        solver(atv.scf.RHF("STO-3G"))
    mf = atv.scf.UHF("STO-3G", 9, 7, max_iter=1)
    td = solver(mf)
    with pytest.raises(RuntimeError, match="converge UHF"):
        td.solve(1)
    mf.calc_energy(_o2_frame())
    assert not mf.converged()
    with pytest.raises(RuntimeError, match="converge UHF"):
        td.solve(1)


@pytest.mark.parametrize("solver", [scf.SfTDA, scf.SfTDHF])
def test_solve_rejects_invalid_counts(solver):
    mf = atv.scf.UHF("STO-3G", 9, 7)
    mf.set_init_guess("minao")
    mf.calc_energy(_o2_frame())
    td = solver(mf)
    for n in (-1, 0, 28):
        with pytest.raises(ValueError, match="n_states"):
            td.solve(n)
