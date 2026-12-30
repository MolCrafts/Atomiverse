"""Uniform force-smoothed LJ through the local drivers."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS", "ATV_BUILD_MD")

import atomiverse as atv
import molpy

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic cube of side 12,
# lj/smooth inner 2.5, pair_coeff 1 1 1.25 0.9375, neighbor 0.3 bin, run 0.
# thermo_modify norm no. Columns: inner, r, pe (= epair) with shift no/yes,
# tag 1 fx and volume times compute pressure NULL pair xx for either shift.
_DIMERS = [
    (1.5, 1.125, -1.1137066094788448, -0.9974813973083221, -2.9489244562974384, -3.317540013334621),
    (1.5, 1.484375, -0.2972061190893624, -0.18098090691883967, -1.1199224926302718, -1.6623849499980583),
    (1.5, 1.5, -0.2802596554829506, -0.1640344433124279, -1.049984348355792, -1.5749765225336887),
    (1.5, 1.515625, -0.26437541978493484, -0.1481502076144121, -0.9836422164288817, -1.4908327342750238),
    (1.5, 1.75, -0.12658822928162616, -0.010363017111103434, -0.276808123089722, -0.4844142154070136),
    (1.5, 2.0, -0.10186195393341942, 0.014363258237103313, 0.01644442212030628, 0.03288884424061255),
    (1.5, 2.25, -0.11225058216268749, 0.003974630007835239, 0.03897866918123305, 0.08770200565777436),
    (1.5, 2.484375, -0.11622374301736949, 0.0000014691531532440294, 0.0002799492582190588, 0.0006954989383879742),
    (1.5, 2.5, 0, 0, 0, 0),
    (1.5, 2.515625, 0, 0, 0, 0),
    (2.5, 2, -0.052479045961744956, -0.038613141850446224, -0.15574908274827823, -0.3114981654965565),
]  # fmt: skip


def _evaluate(xyz, inner, shift, driver=atv.Evaluate):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    for axis, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, column.copy())
    n = len(xyz)
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(n))
    atoms.insert("type_id", np.zeros(n, dtype=np.uint64))
    frame["atoms"] = atoms
    sim = driver(units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJSmooth(1.25, 0.9375, inner, 2.5, energy_shift=shift))
    if driver is atv.md.MD:
        sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    forces = np.column_stack([atoms["f" + axis] for axis in "xyz"])[order]
    return np.array([frame.meta["energy"], frame.meta["energy_pair"], *forces.ravel(), *frame.meta["stress"]])


@pytest.mark.parametrize("inner, r, raw, shifted, fx, xx", _DIMERS)
def test_run_periodic_dimer(inner, r, raw, shifted, fx, xx):
    xyz = [(0.25, 3.25, 4.5), (12.25 - r, 3.25, 4.5)]
    unshifted = _evaluate(xyz, inner, False)
    continuous = _evaluate(xyz, inner, True)
    for actual, energy in [(unshifted, raw), (continuous, shifted)]:
        expected = [energy, energy, fx, 0, 0, -fx, 0, 0, xx, 0, 0, 0, 0, 0]
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)
        np.testing.assert_array_equal(actual[np.array(expected) == 0], 0)
    np.testing.assert_array_equal(unshifted[2:], continuous[2:])
    if r < 2.5 and inner == 1.5:
        assert continuous[0] - unshifted[0] == pytest.approx(0.11622521217052273, rel=1e-8, abs=0)


@pytest.mark.parametrize("driver", [atv.Evaluate, atv.md.MD])
@pytest.mark.parametrize("shift, energy", [(False, -1.100189044507159), (True, -0.5190629836545453)])
def test_run_asymmetric_cluster(driver, shift, energy):
    # Same deck, inner=1.5. Tag-ordered forces and volume times pair pressure
    # in xx, yy, zz, xy, xz, yz order from the same two run 0 calculations.
    xyz = [[0.25, 3.25, 4.5], [11.125, 3.75, 4.875], [1.5, 4.375, 5.125], [0.875, 2.125, 5.75]]
    forces = [
        -1.9299533248979508,
        0.9488878840764893,
        0.9167103273315169,
        2.1339402944988857,
        -0.9491661589904933,
        -0.7117772230229685,
        -0.13387917833716112,
        -0.11641362222988053,
        -0.06999648129817213,
        -0.07010779126377371,
        0.11669189714388449,
        -0.1349366230103762,
    ]
    virial = [
        -2.611849173772557,
        -0.7368267887907325,
        -0.47933503820794093,
        0.9952273367918822,
        0.6289183848966395,
        -0.28283095208525477,
    ]
    actual = _evaluate(xyz, 1.5, shift, driver)
    np.testing.assert_allclose(actual, [energy, energy, *forces, *virial], rtol=1e-8, atol=0)


def test_constructor_exposes_read_only_parameters():
    pair = atv.potentials.pair.LJSmooth(1.25, 0.9375, 1.5, 2.5)
    assert (pair.epsilon, pair.sigma, pair.inner, pair.cutoff, pair.energy_shift) == (1.25, 0.9375, 1.5, 2.5, False)
    with pytest.raises(AttributeError):
        pair.inner = 1.75
