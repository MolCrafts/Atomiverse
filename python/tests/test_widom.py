"""Standalone Widom insertions on molpy snapshots."""

import math

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MC")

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


def test_scalar_models_reject_infinite_temperature(widom):
    with pytest.raises(ValueError, match="temperature"):
        widom(math.inf, 1.0, 1.0, 2.5)
    with pytest.raises(ValueError, match="temperature"):
        widom(math.inf, 2.0, 5, 1, atv.montecarlo.WidomPotential.hard_sphere)


def _snapshot(points, types=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.meta["step"] = 42
    frame.box = molpy.Box.cube(8.0)
    atoms = molpy.Block()
    for key, values in zip("xyz", np.asarray(points, dtype=float).T, strict=True):
        atoms.insert(key, values.copy())
        atoms.insert("f" + key, np.arange(len(points), dtype=float) + 0.125)
    atoms.insert("tag", np.arange(11, 11 + len(points), dtype=np.int32))
    atoms.insert("atomic_number", np.full(len(points), 18, dtype=np.uint32))
    if types is not None:
        atoms.insert("type_id", np.asarray(types, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


_HOST = [(7, 0.5, 0.25), (0.25, 7.25, 7.5), (2.75, 0.5, 0.25)]
_SITES = [(0.25, 0.5, 0.25), (0.5, 0.75, 0.5), _HOST[0], (4, 4, 4)]


def _mixture():
    row = atv.potentials.pair.LJTypeCoeff
    coeffs = [row(9, 0, 0.5, 0.75), row(3, 9, 1, 0.875), row(9, 6, 0.25, 1)]
    w = atv.montecarlo.Widom(temperature=1.25, probe_type=9, coeffs=coeffs, cutoff=2.5, n_trials=1)
    w.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    return w


def test_typed_sample_matches_shifted_lj():
    # Widom (1963), DOI 10.1063/1.1734110. Python 3.12.3 Decimal, 60 digits,
    # _HOST and _SITES in L=8 with _mixture parameters. Direct powers r^-12
    # and r^-6 minus their cutoff values, and the analytic negative gradient.
    w = _mixture()
    host = _snapshot(_HOST, [0, 3, 6])
    sites = _snapshot(_SITES)
    old_host, old_sites = host.copy(), sites.copy()
    w.sample(host, sites)
    _assert_snapshot(host, old_host)
    _assert_snapshot(sites, old_sites)
    for key in ("trial_energies", "trial_weights", "trial_forces"):
        with pytest.raises(AttributeError):
            setattr(w, key, [])
    assert w.n_insertions == 4
    np.testing.assert_allclose(
        w.trial_energies, [-0.2584938395380192, -0.06923474385612804, np.inf, 0], rtol=1e-8, atol=0
    )
    np.testing.assert_allclose(w.trial_weights, [1.2297305392828866, 1.0569504153870805, 0, 1], rtol=1e-8, atol=0)
    np.testing.assert_allclose(
        w.trial_forces,
        [
            [-0.4061033791488, -0.5985246646696769, -0.3591147988018061],
            [-0.10145217520570001, -0.14925574494096205, -0.10562964137730869],
            [np.nan] * 3,
            [0] * 3,
        ],
        rtol=1e-8,
        atol=0,
    )
    assert w.boltzmann_avg == pytest.approx(0.8216702386674918, rel=1e-8, abs=0)
    assert w.mu_ex == pytest.approx(0.24552016740029764, rel=1e-8, abs=0)


def _assert_snapshot(frame, before):
    assert frame.meta.copy() == before.meta.copy()
    for field in ("matrix", "origin", "pbc"):
        np.testing.assert_array_equal(getattr(frame.box, field), getattr(before.box, field))
    assert frame.keys() == before.keys()
    assert set(frame["atoms"]) == set(before["atoms"])
    for key in before["atoms"]:
        np.testing.assert_array_equal(frame["atoms"][key], before["atoms"][key], strict=True)


def test_typed_sample_swaps_types_at_fixed_coordinates():
    # Same Decimal calculation as above with types 0 and 3 exchanged.
    w = _mixture()
    w.sample(_snapshot(_HOST, [3, 0, 6]), _snapshot(_SITES[:1]))
    assert w.n_insertions == 1
    assert w.trial_energies == pytest.approx([-0.442841792867602], rel=1e-8, abs=0)
    assert w.trial_weights == pytest.approx([1.4251448166752437], rel=1e-8, abs=0)
    np.testing.assert_allclose(
        w.trial_forces, [[-1.7273553714816, -0.1260684275059787, -0.07564105650358722]], rtol=1e-8, atol=0
    )
    assert w.mu_ex == pytest.approx(-0.442841792867602, rel=1e-8, abs=0)
    assert w.boltzmann_avg == pytest.approx(1.4251448166752437, rel=1e-8, abs=0)


def test_typed_sample_counts_exclusions_and_replaces_last_batch():
    w = _mixture()
    host = _snapshot(_HOST, [0, 3, 6])
    w.sample(host, _snapshot([_HOST[0], _HOST[0]]))
    assert w.trial_energies == [math.inf, math.inf]
    assert np.isnan(w.trial_forces).all()
    assert w.trial_weights == [0, 0]
    assert w.n_insertions == 2
    assert w.boltzmann_avg == 0
    assert math.isnan(w.mu_ex)
    # Exactly at the cutoff even the unshifted force is excluded.
    w.sample(_snapshot(_HOST[2:], [6]), _snapshot(_SITES[:1]))
    assert w.trial_energies == [0]
    assert w.trial_weights == [1]
    assert w.trial_forces == [[0, 0, 0]]
    assert w.n_insertions == 3
    assert w.boltzmann_avg == pytest.approx(1 / 3, rel=1e-8, abs=0)
    assert w.mu_ex == pytest.approx(1.25 * math.log(3), rel=1e-8, abs=0)


def test_typed_sample_ideal_coincidence_and_empty_host():
    row = atv.potentials.pair.LJTypeCoeff
    w = atv.montecarlo.Widom(1.25, 9, [row(9, t, 0, 1) for t in (0, 3, 6)], 2.5)
    w.set_neighbor(atv.neighbor.NeighborList(2.5))
    empty = _host(0)
    empty.box = molpy.Box.cube(8.0)
    for host in (_snapshot(_HOST, [0, 3, 6]), empty):
        w.sample(host, _snapshot(_SITES))
        assert w.trial_energies == [0] * 4
        assert w.trial_forces == [[0, 0, 0]] * 4
        assert w.trial_weights == [1] * 4
        assert w.mu_ex == 0
        assert w.boltzmann_avg == 1
    assert w.n_insertions == 8


def test_typed_sample_validation_and_seed_replay():
    # At r = sigma the unshifted energy vanishes and the force is 24 epsilon / sigma.
    draws = (2469588189546311528, 2516265689700432462, 8323445853463659930)
    x, y, z = (d / 2**61 for d in draws)
    host = _snapshot([(x - 0.75, y, z)], [0])
    w = _mixture()
    sites = _snapshot(_SITES[:1])
    w.sample(host, sites)
    before = (w.n_insertions, w.boltzmann_avg, w.mu_ex, w.trial_energies, w.trial_weights, w.trial_forces)
    for bad, error in [(_snapshot(_HOST), "type_id"), (_snapshot([(4, 4, 4)], [12]), "host type 12")]:
        old_host, old_sites = bad.copy(), sites.copy()
        with pytest.raises(ValueError, match=error):
            w.sample(bad, sites)
        _assert_snapshot(bad, old_host)
        _assert_snapshot(sites, old_sites)
        with pytest.raises(ValueError, match=error):
            w.sample(bad)
        assert (w.n_insertions, w.boltzmann_avg, w.mu_ex, w.trial_energies, w.trial_weights, w.trial_forces) == before
    for _ in range(2):
        w.sample(host)
        energy = 2 * (0.3**6 - 0.3**12)
        assert w.trial_energies == pytest.approx([energy], rel=1e-8, abs=0)
        np.testing.assert_allclose(w.trial_forces, [[16, 0, 0]], rtol=1e-8, atol=0)
        assert w.trial_weights == pytest.approx([math.exp(-energy / 1.25)], rel=1e-8, abs=0)
        w.reset()
        assert w.n_insertions == 0
        assert w.boltzmann_avg == 0
        assert math.isnan(w.mu_ex)
        assert w.trial_energies == w.trial_weights == w.trial_forces == []


def test_typed_sample_rejects_invalid_site_frames():
    w = _mixture()
    host = _snapshot(_HOST, [0, 3, 6])
    with pytest.raises(ValueError, match="same box"):
        w.sample(host, _host())
    for bad, error in [(_host(0), "at least one"), (_host(units="metal"), "units"), (_host(y=np.nan), "finite")]:
        bad.box = host.box
        with pytest.raises(ValueError, match=error):
            w.sample(host, bad)
    assert w.n_insertions == 0


def test_typed_sample_requires_list_covering_explicit_cutoff():
    row = atv.potentials.pair.LJTypeCoeff(9, 0, 0, 1, cutoff=3)
    w = atv.montecarlo.Widom(1, 9, [row], 2.5)
    with pytest.raises(ValueError, match="set_neighbor"):
        w.sample(_host(0))
    with pytest.raises(ValueError, match="cutoff"):
        w.set_neighbor(atv.neighbor.NeighborList(2.5, 5))
    assert w.n_insertions == 0


def test_typed_constructor_preserves_explicit_coefficients():
    row = atv.potentials.pair.LJTypeCoeff
    rows = [row(3, 9, 1, 0.875, cutoff=2.5), row(9, 0, 0.5, 0.75)]
    w = atv.montecarlo.Widom(1.25, 9, rows, 2.5)
    rows.clear()
    assert w.probe_type == 9
    assert [(r.type_i, r.type_j, r.epsilon, r.sigma, r.cutoff) for r in w.coeffs] == [
        (3, 9, 1, 0.875, 2.5),
        (9, 0, 0.5, 0.75, None),
    ]
    with pytest.raises(AttributeError):
        w.probe_type = 0
    with pytest.raises(AttributeError):
        w.coeffs = []
    with pytest.raises(AttributeError):
        w.coeffs[0].cutoff = 1


def test_typed_constructor_rejects_invalid_parameters():
    row = atv.potentials.pair.LJTypeCoeff
    valid = row(0, 9, 1, 1)
    for rows in (
        [],
        [valid, row(9, 0, 1, 1)],
        [row(0, 3, 1, 1)],
        [row(9, -1, 1, 1)],
        [row(0, 9, -1, 1)],
        [row(0, 9, math.inf, 1)],
        [row(9, 3, 0, 0)],
        [row(9, 3, 1, np.nan)],
        [row(9, 3, 1, 1, np.inf)],
        [row(9, 3, 1, 1, 0)],
    ):
        with pytest.raises(ValueError, match=r"LJ type table|Widom"):
            atv.montecarlo.Widom(1, 9, rows, 2.5)
    for temperature, probe, cutoff, trials in [
        (math.inf, 9, 2.5, 1),
        (0, 9, 2.5, 1),
        (1, -1, 2.5, 1),
        (1, 9, math.inf, 1),
        (1, 9, 0, 1),
        (1, 9, 2.5, 0),
    ]:
        with pytest.raises(ValueError, match=r"LJ type table|Widom"):
            atv.montecarlo.Widom(temperature, probe, [valid], cutoff, trials)


def test_typed_sample_preserves_site_order_across_batches():
    # Repeat the Decimal deck, including one exclusion per four attempts.
    w = _mixture()
    w.sample(_snapshot(_HOST, [0, 3, 6]), _snapshot(_SITES * 100))
    assert w.n_insertions == 400
    assert w.mu_ex == pytest.approx(0.24552016740029764, rel=1e-8, abs=0)
    np.testing.assert_allclose(w.trial_weights, [1.2297305392828866, 1.0569504153870805, 0, 1] * 100, rtol=1e-8, atol=0)
