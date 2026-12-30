"""Singlet BSE transition properties from the public RHF reference."""

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import water_frame

# PySCF 2.15.1, water_frame (Angstrom), Cartesian STO-3G, neutral singlet,
# RKS(xc="hf") thresholds 1e-11/1e-9, all ten dRPA modes, GWExact
# nonlinear eta=1e-8, no frozen orbitals. gw.mo_energy [Ha] below.
# Lpq from pivoted Cholesky of exact MO ERIs (tol=1e-13).
# BSE.kernel("s"), init_ntri=10, residue_thresh=1e-18, nroot=5:
# e * HARTREE2EV, then get_oscillator_strength() moments transposed
# and strengths. Symmetry zeros below 2e-13 are shown as zero.
_QP = [
    -20.036423491561894,
    -1.1860307095965144,
    -0.6161997442398981,
    -0.41715518253223866,
    -0.33071615520383985,
    0.6088701970092928,
    0.7439030942355371,
]
_PIN = {
    True: (
        [12.83062698063662, 15.036210926449808, 16.761202008433113, 19.387830310977783, 22.716569087040163],
        [
            [0.10470878342989347, 0, 0],
            [0, 0, 0],
            [0, 0, -0.43972313826578807],
            [0, -0.3905806796362961, 0],
            [0, 1.4600604296646555, 0],
        ],
        [0.003446451602725704, 0, 0.07940025105756514, 0.07246174714568991, 1.1864309828951989],
    ),
    False: (
        [12.774551768943448, 15.019073489448264, 16.577806271586958, 19.30992925560822, 22.436936468080816],
        [
            [0.09991815662254713, 0, 0],
            [0, 0, 0],
            [0, 0, -0.40920369410981394],
            [0, -0.38804176945801444, 0],
            [0, -1.3348506912354363, 0],
        ],
        [0.0031245866631349245, 0, 0.06800866177443564, 0.07123537468386107, 0.9794607052639398],
    ),
}


@pytest.fixture
def rhf():
    mf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    mf.set_convergence(1e-11, 1e-9)
    return mf


@pytest.mark.parametrize("tda", [True, False])
@pytest.mark.parametrize("move", [False, True])
def test_solve_singlet_transitions(rhf, tda, move):
    frame = water_frame()
    energy, moments, strength = _PIN[tda]
    if move:
        # Rotate 180 degrees around (1,2,3), then shift the origin.
        axis = np.array([1.0, 2.0, 3.0])
        turn = 2 * np.outer(axis, axis) / (axis @ axis) - np.eye(3)
        xyz = np.column_stack([frame["atoms"][key] for key in "xyz"])
        for key, values in zip("xyz", (xyz @ turn + [1.2, -0.7, 0.4]).T, strict=True):
            frame["atoms"][key] = values.copy()
        moments = moments @ turn
    rhf.calc_energy(frame)
    saved = frame.meta["energy"]
    columns = {key: np.array(frame["atoms"][key], copy=True) for key in ("atomic_number", "mass", "x", "y", "z")}
    result = atv.scf.BSE(rhf).solve(n_states=5, tda=tda)
    assert frame.meta["energy"] == saved
    for key, values in columns.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)
    assert isinstance(result, atv.scf.BSEResult)
    assert result.channel == atv.scf.ExcitationChannel.singlet
    assert result.tda is tda
    assert result.gw.converged and result.gw.n_occ == 5
    np.testing.assert_allclose(result.gw.qp_energy_ha, _QP, atol=1e-6, rtol=0)
    assert result.energy_ev.shape == result.oscillator_strength.shape == (5,)
    np.testing.assert_allclose(result.energy_ev, energy, atol=1e-4, rtol=0)
    mu = result.transition_dipole_au
    assert mu.shape == (5, 3)
    phase = np.where(np.sum(mu * moments, axis=1) < 0, -1, 1)
    np.testing.assert_allclose(mu * phase[:, None], moments, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result.oscillator_strength, strength, atol=1e-6, rtol=0)
    expected = (2 / 3) * result.energy_ev / 27.211386245988 * np.sum(mu**2, axis=1)
    np.testing.assert_allclose(result.oscillator_strength, expected, atol=1e-14, rtol=0)


def test_solve_retains_reference_and_owns_arrays():
    mf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    mf.set_convergence(1e-11, 1e-9)
    mf.calc_energy(water_frame())
    solver = atv.scf.BSE(mf)
    del mf
    result = solver.solve()
    del solver
    assert not result.tda and result.energy_ev.shape == (1,)
    for name in ("energy_ev", "oscillator_strength", "transition_dipole_au"):
        array = getattr(result, name)
        saved = array.copy()
        array.fill(0.0)
        np.testing.assert_array_equal(getattr(result, name), saved)
        with pytest.raises(AttributeError):
            setattr(result, name, array)
    dipole = result.transition_dipole_au
    del result
    assert np.linalg.norm(dipole) == pytest.approx(0.09991815662254713, abs=1e-6)


def test_solve_rejects_bad_counts(rhf):
    rhf.calc_energy(water_frame())
    solver = atv.scf.BSE(rhf)
    for count in (-1, 0, 11):
        with pytest.raises(ValueError, match="n_states"):
            solver.solve(count)
    assert solver.solve(10).energy_ev.shape == (10,)


def test_solve_requires_current_reference(rhf):
    solver = atv.scf.BSE(rhf)
    with pytest.raises(RuntimeError, match="calc_energy"):
        solver.solve()
    rhf.calc_energy(water_frame())
    rhf.set_damping(0.2)
    with pytest.raises(RuntimeError, match="calc_energy"):
        solver.solve()
