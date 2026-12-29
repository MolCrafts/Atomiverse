"""Equilibrium observer on the three unit masses of bath_frame(interacting=True).

LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), lj, periodic 12-cube, born
with the coefficients below, shift yes, tail no, skin 0.3, check every step,
fix nve, timestep 0.002, run 6. Thermo pe/ke/temp with norm no and gather_atoms
x/v/f by tag. For steps 1,3,5 sum the squared gathered net forces and the
analytic radial trace 2 (phi'' + 2 phi'/r) over pairs from the gathered x
(Petravic & Delhommelle, JCP 118, 7477, eqs. 5 and 7).
"""

import atomiverse as atv
import numpy as np
import pytest
from _bath import bath_frame
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

# Window -> sample count, last N, D, T_C1, mean N, mean D, T_CONF
WINDOWS = {
    "1-6": (
        3,
        0.5905621725891586,
        10.081497131017919,
        0.0585788167088959,
        0.4956471334653263,
        9.28085619878663,
        0.05340532412625106,
    ),
    "1-3": (
        2,
        0.49007551426110146,
        9.257696719411241,
        0.05293708890177044,
        0.44818961390341017,
        8.880535732670985,
        0.05046875857438939,
    ),
    "4-6": (
        1,
        0.5905621725891586,
        10.081497131017919,
        0.0585788167088959,
        0.5905621725891586,
        10.081497131017919,
        0.0585788167088959,
    ),
}
# Step six, including the unsampled last step of each trajectory.
FINAL = {
    "x": [
        2.0119676177285433,
        2.01198997517846,
        2.0119956252388045,
        3.238032903695728,
        2.2380047957852756,
        2.1130025190070896,
        2.249999478575729,
        3.375005229036264,
        2.5000018557541055,
    ],
    "v": [
        0.9943104345419854,
        0.998268030721309,
        0.9992548895325275,
        -0.9942285035690055,
        -0.9991589636206075,
        -0.9995708543267734,
        -0.00008193097297979666,
        0.00089093289929889,
        0.00031596479424594816,
    ],
    "f": [
        -0.5464809939097668,
        -0.15914947289491843,
        -0.0657609483381158,
        0.5521192906544917,
        0.08017887933938342,
        0.037815653543405235,
        -0.00563829674472493,
        0.07897059355553503,
        0.02794529479471057,
    ],
}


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


@pytest.mark.parametrize("windows", [[(6, "1-6")], [(3, "1-3"), (3, "4-6")]])
def test_run_samples_continuously_and_resets_means(simulation, windows):
    frame = bath_frame(interacting=True)
    md, observer = simulation
    for steps, window in windows:
        md.run(frame, steps)
        count, *expected = WINDOWS[window]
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
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], [1, 2, 3])
    for key, prefix in [("x", ""), ("v", "v"), ("f", "f")]:
        actual = np.column_stack([atoms[prefix + c] for c in "xyz"])[order]
        np.testing.assert_allclose(actual.ravel(), FINAL[key], rtol=1e-8, atol=0)
    assert frame.meta["energy"] == pytest.approx(0.061857826611537596, rel=1e-8)
    assert frame.meta["kinetic"] == pytest.approx(2.9848271903369143, rel=1e-8)
    assert frame.meta["kinetic"] / 3 == pytest.approx(0.9949423967789714, rel=1e-8)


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
