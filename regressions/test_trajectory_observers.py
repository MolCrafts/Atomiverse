"""Streaming trajectory statistics recover the FCC shells and free-particle correlations."""

from collections.abc import Callable
from dataclasses import dataclass

import atomiverse as atv
import numpy as np
from catalog import cases
from ensemble.frames import _gas
from model import Case
from systems import _FCC, System, _lattice


def _fcc(check):
    # Four atoms per 4 Å cubic cell. In units of a/2 the first shells
    # are the signed permutations of (1,1,0), (2,0,0) and (2,1,1).
    # Stop below both (2,2,0) and half the box edge.
    a = 4.0
    xyz = a * _lattice(4, _FCC)
    frame = System(np.full(len(xyz), 18), xyz, np.eye(3) * (4 * a), "metal").frame()
    rdf = atv.md.RDF(r_max=5.25, n_bins=15, freq=3)
    sim = atv.md.MD(dt=0.001, units="metal")
    sim.set_evaluator(atv.md.FixAddForce(0, 0, 0, 0))
    sim.set_observer(rdf)
    sim.enable_profiling("off")
    sim.run(frame, 6)
    sim.run(frame, 4)
    sim.shutdown()
    assert rdf.n_samples == 4  # steps 0, 3, 6, 9
    edges = np.arange(16) * 0.35
    shell_volume = 4 * np.pi / 3 * np.diff(edges**3)
    neighbors = np.zeros(15)
    neighbors[[8, 11, 13]] = [12, 6, 24]
    density = 4 / a**3
    check("bin centers", abs(rdf.bin_centers - (edges[:-1] + 0.175)), 1e-12, "Å")
    check("g(r)", abs(rdf.gr - neighbors / (density * shell_volume)), 1e-9, "1")


def _flight(check):
    # The neighbor list wraps moving atoms, even with zero pair energy.
    frame = System(
        np.full(2, 18),
        np.array([[9.75, 4.0, 2.0], [1.0, 0.25, 8.0]]),
        np.eye(3) * 10,
        "metal",
        columns={"vx": [3.0, 0.0], "vy": [0.0, -4.0]},
    ).frame()
    msd = atv.md.MSD(dt=0.25, freq=2, window=10)
    sim = atv.md.MD(dt=0.125, units="metal")
    sim.set_neighbor(atv.neighbor.NeighborList(2.0, 0.25))
    sim.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.0))
    sim.set_observer(msd)
    sim.enable_profiling("off")
    sim.run(frame, 12)
    sim.run(frame, 13)
    sim.shutdown()
    assert frame["atoms"]["ix"][0] > 0 and frame["atoms"]["iy"][1] < 0
    assert msd.n_frames == 13
    times = 0.25 * np.arange(11)
    speed_sq = (3**2 + 4**2) / 2
    check("lag times", abs(msd.lag_times - times), 1e-12, "ps")
    check("MSD", abs(msd.curve - speed_sq * times**2), 1e-9, "Å²")
    # For a quadratic on equally spaced points the fitted slope equals
    # the derivative at the midpoint of the fit interval (lags 2 to 8).
    slope = speed_sq * (times[2] + times[8])
    check("Einstein slope", abs(6 * msd.diffusion - slope), 1e-9, "Å²/ps")


def _langevin(check):
    # In reduced units k_B = 1. Maxwell velocities and independent bath
    # seeds for each replica, with no removal of centre-of-mass motion.
    temperature, mass, damp, dt = 3.0, 2.0, 0.2, 0.005
    variance = temperature / mass
    replicas, samples, stride, resolution = 16, 2048, 4, 20
    curves = []
    for seed in range(replicas):
        frame = _gas(16, 20.0)
        rng = np.random.default_rng(7300 + seed)
        frame["atoms"].insert("mass", np.full(16, mass))
        for axis in "xyz":
            frame["atoms"].insert("v" + axis, rng.normal(0, np.sqrt(variance), 16))
        vacf = atv.md.VACF(dt=dt * stride, resolution=resolution, freq=stride)
        sim = atv.md.MD(dt=dt, units="lj")
        sim.set_thermostat(atv.md.thermostat.Langevin(temperature, temperature, damp, dt, 3100 + seed))
        sim.set_observer(vacf)
        sim.enable_profiling("off")
        sim.run(frame, (samples - 1) * stride)
        sim.shutdown()
        assert vacf.n_frames == samples
        curves.append(vacf.curve)

    steps = stride * np.arange(resolution + 1)
    check("lag times", abs(vacf.lag_times - steps * dt), 1e-12, "reduced time")
    exact = variance * np.exp(-steps * dt / damp)
    mean = np.mean(curves, axis=0)
    se = np.std(curves, axis=0, ddof=1) / np.sqrt(replicas)

    # Velocity Verlet with drag and white force. In units of thermal speed
    # the half-step velocity follows u' = a u + sqrt(2h) Z. The recorded
    # velocity is (u+u')/2. Stationary Var(u)=1/b gives lag-zero variance
    # 1 and covariance b a^(k-1) for k >= 1 integration steps.
    h = dt / damp
    a, b = 1 - h, 1 - h / 2
    discrete = variance * b * a ** (steps - 1)
    discrete[0] = variance
    step_bias = abs(discrete - exact)
    # The first half kick gives Var(u0)=b²+h/2. Its deficit decays as
    # a^(2i) after i kicks. Bound the geometric sum over origins, plus
    # h/2 for the one pair starting at the initial full-step velocity.
    deficit = 1 / b - (b**2 + h / 2)
    startup = variance * (h / 2 + deficit / (1 - a**2)) / (samples - resolution)
    # All covariances are nonnegative and bounded by the stationary ones.
    # Thus Cov(v_i,mean) and Var(mean) lie in [0,row_sum/samples].
    # Subtracting the sample mean twice and adding its variance changes
    # any lag by at most 2 row_sum/samples.
    row_sum = variance * (1 + 2 * b * a ** (stride - 1) / (1 - a**stride))
    record_bias = 2 * row_sum / samples
    for lag, error in enumerate(abs(mean - exact)):
        bound = 5 * se[lag] + step_bias[lag] + startup + record_bias
        check(f"VACF lag {lag}", error, bound, "reduced velocity squared")


@dataclass(frozen=True)
class Trajectory(Case):
    name: str
    measure: Callable
    needs = ("ATV_BUILD_MD", "ATV_BUILD_ANALYSIS")


ROWS = [
    Trajectory("rdf-fcc", _fcc),
    Trajectory("msd-free-flight", _flight),
    Trajectory("vacf-langevin", _langevin),
]


@cases("row", ROWS)
def test_streamed_curve(row, check):
    row.measure(check)
