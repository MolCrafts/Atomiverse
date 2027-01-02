"""Equilibrium observer on the three unit masses of bath_frame(interacting=True).

LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), lj, periodic 12-cube, born
with the coefficients below, shift yes, tail no, skin 0.3, check every step,
fix nve, timestep 0.002, run 6, gather_atoms x/f by tag. For steps 1,3,5 sum the squared gathered net forces and the
analytic radial trace 2 (phi'' + 2 phi'/r) over pairs from the gathered x
(Petravic & Delhommelle, JCP 118, 7477, eqs. 5 and 7).
"""

import atomiverse as atv
import numpy as np
import pytest
from _bath import bath_frame
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

# Steps 1-3 and 4-6: sample count, last N, D, T_C1, mean N, mean D, T_CONF
WINDOWS = [
    (
        2,
        0.49007551426110146,
        9.257696719411241,
        0.05293708890177044,
        0.44818961390341017,
        8.880535732670985,
        0.05046875857438939,
    ),
    (
        1,
        0.5905621725891586,
        10.081497131017919,
        0.0585788167088959,
        0.5905621725891586,
        10.081497131017919,
        0.0585788167088959,
    ),
]


@pytest.fixture
def simulation():
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    r = 2.5
    md.set_neighbor(atv.neighbor.NeighborList(r, 0.3))
    md.set_evaluator(
        atv.potentials.pair.Born([1], [1], [2 / (3 * r**6)], [r / 6], [r], [1.0], [r**2 / 4], r, energy_shift=True)
    )
    observer = atv.md.ConfigurationalTemperature(every=2)
    md.set_observer(observer)
    return md, observer


def test_run_samples_continuously_and_resets_means(simulation):
    frame = bath_frame(interacting=True)
    md, observer = simulation
    for count, *expected in WINDOWS:
        md.run(frame, 3)
        assert observer.samples == count
        actual = (
            observer.force_sq,
            observer.laplacian,
            observer.temperature,
            observer.mean_force_sq,
            observer.mean_laplacian,
            observer.mean_temperature,
        )
        assert actual == pytest.approx(expected, rel=1e-8, abs=1e-8)


@pytest.mark.parametrize("distance", [2.49, 2.51])
def test_curvature_cuts_off_inside_the_skin(simulation, distance):
    # A unit bond keeps the denominator positive on both sides of the cutoff.
    frame = bath_frame(interacting=False)
    atoms = frame["atoms"]
    atoms.insert("x", np.array([2.0, 3.0, 3.0 + distance]))
    for c in "xyz":
        atoms.insert("v" + c, np.zeros(3))
    frame["atoms"] = atoms
    md, observer = simulation
    md.run(frame, 1)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    x = np.asarray(atoms["x"])[order]
    assert (x[2] - x[1] < 2.5) == (distance < 2.5)
    expected = np.zeros(3)
    trace = 0.0
    energy = 0.0
    a, rho, b = 2 / (3 * 2.5**6), 2.5 / 6, 1.5625
    for i, r in enumerate(np.diff(x)):
        if r < 2.5:
            e = a * np.exp((2.5 - r) / rho)
            energy += e - 1 / r**6 + b / r**8 - (a - 1 / 2.5**6 + b / 2.5**8)
            first = -e / rho + 6 / r**7 - 8 * b / r**9
            second = e / rho**2 - 42 / r**8 + 72 * b / r**10
            expected[i] += first
            expected[i + 1] -= first
            trace += 2 * (second + 2 * first / r)
    assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8)
    fx = np.asarray(atoms["fx"])[order]
    np.testing.assert_allclose(fx[expected != 0], expected[expected != 0], rtol=1e-8, atol=0)
    np.testing.assert_allclose(fx[expected == 0], 0, atol=1e-10)
    np.testing.assert_allclose([atoms["fy"], atoms["fz"]], 0, atol=1e-10)
    assert observer.laplacian == pytest.approx(trace, rel=1e-8)
    assert observer.force_sq == pytest.approx(expected @ expected, rel=1e-8)


def test_lj_cut_drives_gear_and_observer():
    frame = bath_frame(interacting=True)
    md = atv.md.MD(units="lj")
    gear = atv.md.integrator.GearPC(0.001, atv.md.thermostat.ConfigurationalThermostat(1.0, 10.0))
    md.set_integrator(gear)
    md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    md.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    observer = atv.md.ConfigurationalTemperature()
    md.set_observer(observer)
    md.run(frame, 2)
    assert observer.samples == 2
    assert observer.force_sq > 0
    assert np.isfinite(observer.mean_temperature)
    assert np.isfinite(gear.configurational_temperature)
    assert 0 < abs(gear.xi) < np.inf


@pytest.mark.parametrize("extra, message", [("attraction", r"r\^-4"), ("coulomb", "coul/cut.*supplies no curvature")])
def test_lj_cut_refuses_unaccounted_forces_with_observer(extra, message):
    pair = atv.potentials.pair
    lj = pair.LJCut([pair.LJTypeCoeff(1, 1, 1.0, 1.0)], 2.5)
    if extra == "attraction":
        lj.set_r4_attraction([pair.R4TypeCoeff(1, 1, 0.2, 1.0, 2.0)])
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    md.set_evaluator(lj)
    if extra == "coulomb":
        md.set_evaluator(pair.CoulCut(2.5))
    md.set_observer(atv.md.ConfigurationalTemperature())
    with pytest.raises(RuntimeError, match=message):
        md.run(bath_frame(interacting=True), 1)
