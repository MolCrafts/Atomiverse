"""The Python boundary of Irc: evaluators, modes, snapshots and failures."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_PATH")

import atomiverse
from atomiverse.path import Irc

MODE = np.array([1.0, 0, 0, 0, 0, 0])


def ridge(frame):
    """V = (-x0**2 + 8 x1**2) / 2."""
    x = np.asarray(frame["atoms"]["x"])
    k = np.array([-1.0, 8.0])
    frame.meta["energy"] = float(k @ x**2 / 2)
    frame["atoms"]["fx"] = -k * x
    frame["atoms"]["fy"] = frame["atoms"]["fz"] = np.zeros(2)


@pytest.fixture
def saddle():
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    for key in "xyz":
        atoms.insert(key, np.zeros(2))
    atoms.insert("mass", np.array([1.0, 16.0]))
    f["atoms"] = atoms
    return f


def test_defaults_and_preconditions(saddle):
    assert atomiverse.path.Irc is Irc
    irc = Irc()
    with pytest.raises(RuntimeError):
        irc.forward_image(0)
    with pytest.raises(RuntimeError):
        _ = irc.backward_energies
    with pytest.raises(RuntimeError):
        irc.run(saddle, MODE)
    irc.set_evaluator(ridge)
    for bad in (np.zeros(6), np.ones(3), np.full(6, np.nan)):
        with pytest.raises(ValueError, match=r"nonzero mode|three mode components|finite mode"):
            irc.run(saddle, bad)
    # The energy rises along the second atom.
    with pytest.raises(ValueError, match="energy rises"):
        irc.run(saddle, np.array([0, 0, 0, 1.0, 0, 0]))


def test_all_atoms_move_by_their_mass(saddle):
    irc = Irc(step=0.01, max_steps=2, kick=0.5)
    irc.set_evaluator(ridge)
    irc.run(saddle, np.array([0.8, 0, 0, 0.6, 0, 0]))
    image = irc.forward_image(0)
    # x = kick * mode / mass**0.5
    np.testing.assert_allclose(image["atoms"]["x"], [0.4, 0.075], rtol=1e-12)
    later = irc.forward_image(2)["atoms"]["x"]
    assert later[0] > 0.4 and later[1] < 0.075
    assert irc.saddle_energy == 0
    np.testing.assert_allclose(irc.forward_coordinates, [0.5, 0.51, 0.52], rtol=1e-9)


def test_owned_snapshots(saddle):
    irc = Irc(max_steps=1, kick=0.1)
    irc.set_evaluator(ridge)
    irc.run(saddle, MODE)
    np.testing.assert_array_equal(saddle["atoms"]["x"], [0, 0])
    assert "energy" not in saddle.meta
    energies = irc.forward_energies
    assert isinstance(energies, tuple)
    assert len(energies) == 2
    image = irc.forward_image(0)
    image["atoms"]["x"] = np.ones(2)
    image.meta["energy"] = 99.0
    kept = irc.forward_image(0)
    assert kept["atoms"]["x"][0] == pytest.approx(0.1)
    assert irc.backward_image(0)["atoms"]["x"][0] == pytest.approx(-0.1)
    with pytest.raises(IndexError):
        irc.backward_image(-1)
    with pytest.raises(IndexError):
        irc.forward_image(irc.forward_updates + 1)
    assert not irc.forward_converged and not irc.backward_converged
    del irc
    assert kept.meta["energy"] == energies[0]


def test_failed_run_preserves_previous_result(saddle):
    calls = []

    def fails_later(frame):
        calls.append(1)
        if len(calls) > 6:
            raise LookupError("no forces")
        ridge(frame)

    irc = Irc(max_steps=1, kick=0.1)
    irc.set_evaluator(fails_later)
    irc.run(saddle, MODE)
    expected = irc.forward_energies, irc.backward_energies
    calls.extend([1] * 6)
    with pytest.raises(LookupError, match="no forces"):
        irc.run(saddle, MODE)
    assert (irc.forward_energies, irc.backward_energies) == expected
    assert irc.forward_image(0)["atoms"]["x"][0] == pytest.approx(0.1)
