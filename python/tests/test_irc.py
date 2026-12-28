"""Ownership and validation at the one-particle IRC boundary."""

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_PATH")

import atomiverse
from atomiverse.path import Irc


@pytest.fixture
def saddle():
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, value in zip("xyz", (-0.822, 0.624, 0.0)):
        atoms.insert(key, np.array([value]))
    f["atoms"] = atoms
    return f


def test_defaults_and_preconditions(saddle):
    assert atomiverse.Irc is Irc
    irc = Irc()
    with pytest.raises(RuntimeError):
        irc.forward_image(0)
    with pytest.raises(RuntimeError):
        _ = irc.backward_energies
    with pytest.raises(RuntimeError):
        irc.run(saddle)
    irc.use_muller_brown()
    with pytest.raises(ValueError):
        irc.run(saddle, 0, 0)
    irc.run(saddle)
    assert irc.forward_image(0)["atoms"]["y"][0] == pytest.approx(0.674)
    with pytest.raises(IndexError):
        irc.backward_image(-1)
    with pytest.raises(IndexError):
        irc.forward_image(irc.forward_updates + 1)


def test_normalized_mode_and_owned_snapshots(saddle):
    irc = Irc(max_steps=1, kick=0.1)
    irc.use_muller_brown()
    irc.run(saddle, 3, 4)
    assert saddle["atoms"]["x"][0] == -0.822
    assert saddle["atoms"]["y"][0] == 0.624
    assert "energy" not in saddle.meta
    energies = irc.forward_energies
    assert isinstance(energies, tuple)
    assert len(energies) == 2
    image = irc.forward_image(0)
    assert image["atoms"]["x"][0] == pytest.approx(-0.762)
    image["atoms"]["y"] = np.array([4.0])
    image.meta["energy"] = 99.0
    kept = irc.forward_image(0)
    assert kept["atoms"]["y"][0] == pytest.approx(0.704)
    assert irc.backward_image(0)["atoms"]["y"][0] == pytest.approx(0.544)
    saddle["atoms"]["x"] = np.array([0.0])
    irc.run(saddle)
    assert irc.forward_energies != energies
    del irc
    assert kept.meta["energy"] == energies[0]
    assert kept["atoms"]["x"][0] == pytest.approx(-0.762)


def test_mode_scale_and_budget(saddle):
    irc = Irc(max_steps=1)
    irc.use_muller_brown()
    irc.run(saddle, 1, 1)
    assert not irc.forward_converged and not irc.backward_converged
    expected = irc.forward_energies, irc.backward_energies
    for scale in (np.finfo(float).max, np.finfo(float).tiny):
        irc.run(saddle, -scale, -scale)
        assert (irc.backward_energies, irc.forward_energies) == expected
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            irc.run(saddle, bad, 1)


def test_unresolved_kick_preserves_previous_result(saddle):
    irc = Irc(kick=1e-20, max_steps=1)
    irc.use_muller_brown()
    with pytest.raises(RuntimeError, match="displacement below coordinate resolution"):
        irc.run(saddle)

    saddle["atoms"]["x"] = np.array([0.0])
    irc.run(saddle, 1, 0)
    expected = irc.forward_energies, irc.backward_energies
    with pytest.raises(RuntimeError, match="displacement below coordinate resolution"):
        irc.run(saddle)
    assert (irc.forward_energies, irc.backward_energies) == expected
    assert irc.forward_image(0)["atoms"]["x"][0] == 1e-20
    assert irc.backward_image(0)["atoms"]["x"][0] == -1e-20
