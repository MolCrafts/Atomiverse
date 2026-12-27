"""Harmonic exchange through a borrowed molpy Frame."""

import math

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_PATH")

import atomiverse
from atomiverse import HRemd, units


def test_top_level_export():
    assert HRemd is atomiverse.path.HRemd
    assert "HRemd" in atomiverse.__all__


def dimer(masses=(39.948, 39.948)):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([73, 11], dtype=np.int32))
    if masses is not None:
        atoms.insert("mass", np.array(masses, dtype=float))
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
        if accepted:
            m = frame.meta
            assert sum(m["stress"][:3]) == pytest.approx(
                -r * (r - 4), abs=1e-12, rel=1e-12
            )
            assert sum(m["stress_kinetic"][:3]) == pytest.approx(
                2 * m["kinetic"], abs=1e-12, rel=1e-12
            )
            assert m["conserved"] == pytest.approx(
                energy + m["kinetic"] + m["thermostat_energy"], abs=1e-12, rel=1e-12
            )
        results.append((r, energy))
    assert results[0] == results[1]


@pytest.mark.parametrize("masses", [None, (0, 39.948), (0, 0), (-1, 1), (1, np.nan)])
def test_run_requires_positive_masses(masses):
    h = HRemd(73, 11, 4.0, [1.0, 4.0], 300.0, 0.001, 1, 11, 0.1, units="metal")
    with pytest.raises(ValueError, match="finite positive atoms.mass"):
        h.run(dimer(masses), 1)
    assert h.exchange_attempts() == 0


def test_run_retries_failed_selection_like_fresh_ladder():
    args = (73, 11, 4.0, [1.0, 4.0], 300.0, 0.001, 1, 11, 0.1)
    h = HRemd(*args, units="metal")
    frame = dimer()
    atoms = frame["atoms"]
    atoms.insert("tag", np.array([73, 12], dtype=np.int32))
    frame["atoms"] = atoms
    with pytest.raises(RuntimeError, match="missing tag"):
        h.run(frame, 1)
    assert h.exchange_attempts() == 0
    atoms = frame["atoms"]
    atoms.insert("tag", np.array([73, 11], dtype=np.int32))
    frame["atoms"] = atoms
    h.run(frame, 1)
    fresh = dimer()
    HRemd(*args, units="metal").run(fresh, 1)
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"][axis], fresh["atoms"][axis])
    assert frame.meta["energy"] == fresh.meta["energy"]


@pytest.mark.parametrize("style", ["metal", "si"])
def test_run_requires_unchanged_owner(style):
    frame = dimer() if style == "metal" else units.convert(dimer(), style)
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
