"""Harmonic exchange through a borrowed molpy Frame."""

import math

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_PATH")

import atomiverse
from atomiverse import HRemd


def test_top_level_export():
    assert HRemd is atomiverse.path.HRemd
    assert "HRemd" in atomiverse.__all__


def dimer():
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([73, 11], dtype=np.int32))
    atoms.insert("mass", np.full(2, 39.948))
    atoms.insert("x", np.array([29.0, 3.6]))
    for axis in "yz":
        atoms.insert(axis, np.zeros(2))
    frame["atoms"] = atoms
    return frame


@pytest.mark.parametrize("dt,steps,accepted", [(1e-7, 1, 1), (0.001, 20, 0)])
def test_run_energy_and_replay(dt, steps, accepted):
    results = []
    for _ in range(2):
        frame = dimer()
        h = HRemd(73, 11, 4.0, [1.0, 4.0], 300.0, dt, steps, 11, 0.1, units="metal")
        h.run(frame, 1)
        assert h.exchange_attempts() == 1
        assert h.exchange_accepts() == accepted
        atoms = frame["atoms"]
        np.testing.assert_array_equal(atoms["tag"], [73, 11])
        r = math.hypot(*(math.remainder(np.diff(atoms[a])[0], 30) for a in "xyz"))
        energy = frame.meta["energy"]
        assert energy == pytest.approx(0.5 * (r - 4) ** 2, abs=1e-12, rel=1e-12)
        results.append((r, energy))
    assert results[0] == results[1]


def test_run_requires_unchanged_owner():
    frame = dimer()
    h = HRemd(73, 11, 4.0, [1.0, 4.0], 300.0, 0.001, 1, 11, 0.1, units="metal")
    h.run(frame, 1)
    h.run(frame, 1)
    assert h.exchange_attempts() == 2
    with pytest.raises(ValueError, match="same unchanged Frame"):
        h.run(dimer(), 1)
    atoms = frame["atoms"]
    atoms.insert("x", np.array([28.0, 3.6]))
    frame["atoms"] = atoms
    with pytest.raises(ValueError, match="same unchanged Frame"):
        h.run(frame, 1)


@pytest.mark.parametrize(
    "bad",
    [
        dict(tag_j=73),
        dict(center=-1),
        dict(lambdas=[1, 0]),
        dict(lambdas=[1, 1]),
        dict(dt=float("inf")),
        dict(thermostat_tau=0),
        dict(temperature=0),
        dict(steps_per_exchange=0),
    ],
)
def test_constructor_rejects_invalid_ladder(bad):
    args = dict(
        tag_i=73,
        tag_j=11,
        center=4.0,
        lambdas=[1, 4],
        temperature=300,
        dt=0.001,
        steps_per_exchange=1,
        seed=11,
        thermostat_tau=0.1,
        units="metal",
    )
    with pytest.raises(ValueError):
        HRemd(**(args | bad))
