"""Singlet BSE transition properties from the public RHF reference."""

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import water_frame


@pytest.fixture
def rhf():
    mf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
    mf.set_convergence(1e-11, 1e-9)
    return mf


def test_solve_singlet_transitions(rhf):
    frame = water_frame()
    rhf.calc_energy(frame)
    saved = frame.meta["energy"]
    columns = {key: np.array(frame["atoms"][key], copy=True) for key in ("atomic_number", "mass", "x", "y", "z")}
    result = atv.scf.BSE(rhf).solve(n_states=2, tda=True)
    assert frame.meta["energy"] == saved
    for key, values in columns.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)
    assert isinstance(result, atv.scf.BSEResult)
    assert result.channel == atv.scf.ExcitationChannel.singlet
    assert result.tda is True
    assert result.gw.converged and result.gw.n_occ == 5
    assert len(result.gw.qp_energy_ha) == 7
    assert result.energy_ev.shape == result.oscillator_strength.shape == (2,)
    assert result.transition_dipole_au.shape == (2, 3)
    # First TDA singlet from the C++ water reference.
    assert result.energy_ev[0] == pytest.approx(12.83062698063662, abs=1e-4)
    assert result.oscillator_strength[0] == pytest.approx(0.0034464516027257067, abs=1e-6)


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
