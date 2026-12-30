"""Spin-flip residuals belong to the returned result."""

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import h2_frame, scf


@pytest.mark.parametrize("solver", [scf.SfTDA, scf.SfTDHF])
def test_solve_one_root(solver):
    mf = atv.scf.UHF("STO-3G", 2, 0)
    mf.calc_energy(h2_frame())
    td = solver(mf)
    del mf
    with pytest.raises(ValueError, match="n_states"):
        td.solve(n_states=0)
    result = td.solve(n_states=1)
    del td
    assert result.channel == atv.scf.ExcitationChannel.triplet
    assert result.tda == (solver is scf.SfTDA)
    assert not result.alda
    assert result.energy_ev.shape == result.oscillator_strength.shape == (1,)
    assert result.transition_dipole_au.shape == (1, 3)
    norms = result.residual_norm_ha
    assert norms.shape == (1,)
    assert 0 <= norms[0] < 1e-9
    norms.fill(np.nan)
    assert np.isfinite(result.residual_norm_ha).all()
    with pytest.raises(AttributeError):
        result.residual_norm_ha = norms
