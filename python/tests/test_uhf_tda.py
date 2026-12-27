"""Reference lifetime and spectrum ownership for unrestricted CIS."""

import numpy as np
import pytest

import atomiverse as av
from test_hf_bindings import scf
from test_scf import _o2_frame


def test_constructor_requires_uhf():
    assert av.UHFTDA is scf.UHFTDA
    with pytest.raises(TypeError):
        av.UHFTDA(av.RHF("STO-3G"))


def test_run_requires_convergence():
    mf = av.UHF("STO-3G", 9, 7, max_iter=1)
    td = av.UHFTDA(mf)
    with pytest.raises(RuntimeError, match="converge UHF"):
        td.run(1)
    mf.run(_o2_frame())
    assert not mf.converged()
    with pytest.raises(RuntimeError, match="converge UHF"):
        td.run(1)


def test_run_retains_reference_and_owns_each_spectrum():
    mf = av.UHF("STO-3G", 9, 7)
    mf.init_guess = "minao"
    mf.run(_o2_frame())
    td = av.UHFTDA(mf)
    del mf
    for count in (0, -1, 31):
        with pytest.raises(ValueError, match="n_states"):
            td.run(count)
    first = td.run(n_states=1)
    full = td.run(30)
    del td
    assert isinstance(full, av.ExcitedStatesResult)
    assert full.tda and not full.alda
    assert full.energy_ev.shape == full.oscillator_strength.shape == (30,)
    assert full.transition_dipole_au.shape == (30, 3)
    assert np.all(np.diff(full.energy_ev) >= 0)
    assert first.energy_ev == pytest.approx(full.energy_ev[:1])
    assert first.oscillator_strength == pytest.approx(full.oscillator_strength[:1])
