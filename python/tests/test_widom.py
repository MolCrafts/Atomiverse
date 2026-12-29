"""Standalone Widom insertions on molpy snapshots."""

import math

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaWidom") else ["cpu"])
def widom(request):
    from functools import partial

    return partial(atv.montecarlo.Widom, device=request.param)


def test_device_selection():
    assert isinstance(atv.montecarlo.Widom(1, 1, 1, 2.5), atv.montecarlo.Widom)
    with pytest.raises(ValueError, match="device"):
        atv.montecarlo.Widom(1, 1, 1, 2.5, device="unknown")


def _host(count=1, units="lj", **coordinates):
    frame = molpy.Frame()
    if units is not None:
        frame.meta["units_style"] = units
    atoms = molpy.Block()
    for axis in "xyz":
        atoms.insert(axis, np.full(count, coordinates.get(axis, 0.0), dtype=np.float64))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(12.0)
    return frame


def test_lj_empty_host(widom):
    w = widom(temperature=1.0, epsilon=0.5, sigma=1.0, cutoff=2.5)
    w.sample(_host(0))
    assert w.n_insertions == 1000
    assert w.boltzmann_avg == 1.0
    assert w.mu_ex == 0.0
    for name in ("n_insertions", "boltzmann_avg", "mu_ex"):
        with pytest.raises(AttributeError):
            setattr(w, name, 1)


@pytest.mark.parametrize("r", [0.0, 0.5, 1.125])
def test_lj_seeded_insertion_at_low_temperature(widom, r):
    frame = _host()
    frame.box = molpy.Box.cube(8.0)
    # First three mt19937_64 draws for seed 1, scaled to the box.
    draws = (2469588189546311528, 2516265689700432462, 8323445853463659930)
    atoms = molpy.Block()
    for axis, draw in zip("xyz", draws, strict=True):
        atoms.insert(axis, np.array([draw / 2**61 + (r if axis == "x" else 0)]))
    frame["atoms"] = atoms
    w = widom(0.001, 1.0, 1.0, 2.5, 1, 1)
    w.sample(frame)
    assert w.n_insertions == 1
    energy = math.inf
    if r == 0:
        assert w.boltzmann_avg == 0
        assert math.isnan(w.mu_ex)
    else:
        # One finite trial gives the shifted pair energy even if exp(-U/T)
        # is outside the range of double precision.
        energy = 4 * (r**-12 - r**-6 - 2.5**-12 + 2.5**-6)
        assert w.boltzmann_avg == (0 if energy > 0 else math.inf)
        assert w.mu_ex == pytest.approx(energy, rel=1e-14)

    w.sample(_host(0))
    assert w.n_insertions == 2
    assert w.mu_ex == pytest.approx(min(0, energy) + 0.001 * math.log(2), abs=1e-14)


def test_hard_sphere_free_volume_and_seeded_reset(widom):
    frame = _host()
    w = widom(
        temperature=298.15,
        diameter=2.0,
        n_trials=500_000,
        seed=20260723,
        potential=atv.montecarlo.WidomPotential.hard_sphere,
    )
    w.sample(frame)
    first = w.boltzmann_avg
    p = 1 - 4 * math.pi * 2**3 / (3 * 12**3)
    assert w.n_insertions == 500_000
    assert abs(first - p) <= 5 * math.sqrt(p * (1 - p) / 500_000)
    assert abs(w.mu_ex + 298.15 * math.log(p)) < 0.002 * 298.15
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"][axis], [0.0])
    assert frame.meta["units_style"] == "lj"

    w.sample(_host(0))
    assert w.n_insertions == 1_000_000
    assert w.boltzmann_avg == pytest.approx((1 + first) / 2, abs=1e-15)
    w.reset()
    assert w.n_insertions == 0
    assert w.boltzmann_avg == 0
    assert math.isnan(w.mu_ex)
    w.sample(frame)
    assert w.boltzmann_avg == first


def test_all_overlaps_count(widom):
    w = widom(1.0, 12.0, 100, 42, atv.montecarlo.WidomPotential.hard_sphere)
    w.sample(_host())
    assert w.n_insertions == 100
    assert w.boltzmann_avg == 0
    assert math.isnan(w.mu_ex)


@pytest.mark.parametrize("units", [None, "metal"])
def test_units_required(widom, units):
    w = widom(1.0, 1.0, 1.0, 2.5)
    with pytest.raises(ValueError, match="units"):
        w.sample(_host(units=units))
    assert w.n_insertions == 0


@pytest.mark.parametrize("axis,value", [("x", np.nan), ("y", np.inf), ("z", -np.inf)])
def test_nonfinite_coordinate_preserves_seed_and_totals(widom, axis, value):
    valid = _host()
    bad = _host(**{axis: value})

    w = widom(1.0, 1.0, 1.0, 2.5)
    w.sample(valid)
    before = (w.n_insertions, w.boltzmann_avg, w.mu_ex)
    with pytest.raises(ValueError, match="finite"):
        w.sample(bad)
    assert (w.n_insertions, w.boltzmann_avg, w.mu_ex) == before

    w.sample(valid)
    control = widom(1.0, 1.0, 1.0, 2.5)
    control.sample(valid)
    control.sample(valid)
    assert w.n_insertions == control.n_insertions
    assert w.mu_ex == pytest.approx(control.mu_ex, rel=1e-12)


def test_tilted_cell_rejected(widom):
    frame = _host()
    frame.box = molpy.Box(molpy.core.Cell.matrix([[12, 1, 0], [0, 12, 0], [0, 0, 12]]))
    w = widom(1.0, 1.0, 1.0, 2.5)
    with pytest.raises(ValueError, match="orthorhombic"):
        w.sample(frame)
    assert w.n_insertions == 0


@pytest.mark.parametrize("field", ["temperature", "epsilon", "sigma", "cutoff", "n_trials"])
def test_invalid_lj_parameters(widom, field):
    args = {
        "temperature": 1.0,
        "epsilon": 1.0,
        "sigma": 1.0,
        "cutoff": 2.5,
        "n_trials": 5,
    }
    args[field] = 0
    with pytest.raises(ValueError, match=field):
        widom(**args)


def test_invalid_hard_sphere_tag(widom):
    with pytest.raises(ValueError, match="hard_sphere"):
        widom(1.0, 2.0, 5, 1, atv.montecarlo.WidomPotential.lj_cut)
