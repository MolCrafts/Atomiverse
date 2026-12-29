"""Nose-Hoover NVT, MTK NPT and Berendsen on ``MD(device="cuda")``.

The CUDA handle takes the CPU parameter objects unchanged —
``set_thermostat(NoseHoover(T, tau_T, dt))`` and
``set_integrator(NoseHooverNH(...))`` — so these tests drive both devices
through one Python surface:

* parity: one step from the same state on CPU and CUDA agrees to the
  stated tolerance (64-bit fixed-point forces resolve 2.4e-13 eV/Å; an
  FP32 build widens it by the rounding of ``_state_bounds``);
* refusals: combinations the CUDA backend cannot run (or that make no
  sense on either device) raise with a how-to.

The ensembles themselves are rows of ``regressions/test_ensemble.py``.
"""

from __future__ import annotations

import math

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from _precision import motion_tolerance, narrowed, tolerance
from atomiverse._binding import _cpp, extension_available

skip_module_unless("ATV_BUILD_MD")

from atomiverse import units
from atomiverse.md import MD, InitVelocity
from atomiverse.md.barostat import BerendsenBarostat
from atomiverse.md.integrator import (
    NoseHooverNH,
    NvtSllod,
    ParrinelloRahmanNPT,
    VelocityVerlet,
)
from atomiverse.md.thermostat import CSVR, Langevin, NoseHoover
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

_HAS_CUDA_MD: bool = extension_available() and hasattr(_cpp, "_CudaMD")
_HAS_KSPACE: bool = extension_available() and hasattr(_cpp, "KSpacePPPM")
needs_cuda = pytest.mark.skipif(not _HAS_CUDA_MD, reason="needs ATV_BUILD_CUDA")
needs_kspace = pytest.mark.skipif(not _HAS_KSPACE, reason="needs ATV_BUILD_KSPACE")

#: LAMMPS ``units metal`` (eV, Å, ps, amu, K), the style every MD here
#: runs in: k_B [eV/K] and 1 amu·Å²/ps² in eV (CODATA 2018).
_KB = 8.617333262145179e-5
_MVV2E = 1.0364269656262175e-4
_COULOMB = 14.399645478485  # [eV Å / e²]

#: Ar Lennard-Jones (LAMMPS-style metal units).
_EPS = 0.0104  # [eV]
_SIG = 3.4  # [Å]
_MASS = 39.948  # [amu]
_CUTOFF = 8.5  # [Å]
_SKIN = 0.5  # [Å]
_SIDE = 6  # 6³ = 216 atoms; cell > 2 (cutoff + skin) for every spacing used


def _ar_frame(
    spacing: float,
    temperature: float,
    seed: int = 7,
    charge: float = 0.0,
    tilt: float = 0.0,
) -> molpy.Frame:
    """Simple-cubic Ar with Maxwell-Boltzmann velocities at ``temperature``.

    @param spacing: Lattice spacing [Å]; the cubic cell edge is 6·spacing.
    @param temperature: Initial kinetic temperature [K] (COM motion removed,
        then rescaled to exactly this value over 3N-3 DOF).
    @param charge: Rock-salt ±charge [e] per site; 0 omits the column.
    @param tilt: xy tilt [Å]; nonzero makes the cell triclinic.
    """
    grid = (np.arange(_SIDE) + 0.5) * spacing
    gx, gy, gz = np.meshgrid(grid, grid, grid, indexing="ij")
    n = gx.size
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3)) * math.sqrt(_KB * temperature / (_MASS * _MVV2E))
    v -= v.mean(axis=0)
    t_now = np.sum(_MASS * v * v) * _MVV2E / ((3 * n - 3) * _KB)
    v *= math.sqrt(temperature / t_now)
    atoms = molpy.Block()
    atoms.insert("x", gx.ravel().astype(np.float64))
    atoms.insert("y", gy.ravel().astype(np.float64))
    atoms.insert("z", gz.ravel().astype(np.float64))
    atoms.insert("vx", np.ascontiguousarray(v[:, 0]))
    atoms.insert("vy", np.ascontiguousarray(v[:, 1]))
    atoms.insert("vz", np.ascontiguousarray(v[:, 2]))
    atoms.insert("mass", np.full(n, _MASS, dtype=np.float64))
    atoms.insert("atomic_number", np.full(n, 18, dtype=np.uint32))
    atoms.insert("type_id", np.full(n, 1, dtype=np.uint32))
    if charge != 0.0:
        ijk = np.indices((_SIDE,) * 3).reshape(3, -1).sum(axis=0)
        atoms.insert("charge", np.where(ijk % 2 == 0, charge, -charge))
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame["atoms"] = atoms
    edge = _SIDE * spacing
    if tilt == 0.0:
        frame.box = molpy.Box.cube(edge)
    else:
        frame.box = molpy.Box.from_lengths_tilts([edge, edge, edge], [tilt, 0.0, 0.0])
    return frame


def _columns(frame: molpy.Frame, key: str) -> np.ndarray:
    return np.asarray(frame["atoms"][key], dtype=np.float64)


def _temperature(frame: molpy.Frame) -> float:
    """Kinetic temperature [K] from the velocity columns, 3N-3 DOF."""
    m = _columns(frame, "mass")
    v2 = sum(_columns(frame, k) ** 2 for k in ("vx", "vy", "vz"))
    return float(np.sum(m * v2) * _MVV2E / ((3 * m.size - 3) * _KB))


def _lj_md(device: str) -> MD:
    sim = MD(device=device, units="metal")
    sim.set_neighbor(NeighborList(_CUTOFF, _SKIN))
    sim.set_evaluator(LJCut(_EPS, _SIG, _CUTOFF))
    return sim


def _by_tag(frame: molpy.Frame) -> np.ndarray:
    atoms = frame["atoms"]
    return np.argsort(np.asarray(atoms["tag"])) if "tag" in atoms else slice(None)


def _unwrapped(frame: molpy.Frame) -> np.ndarray:
    lengths = np.asarray(frame.box.lengths, dtype=np.float64)
    cols = []
    for d, (k, img) in enumerate((("x", "ix"), ("y", "iy"), ("z", "iz"))):
        x = _columns(frame, k)
        if img in frame["atoms"]:
            x = x + lengths[d] * np.asarray(frame["atoms"][img], dtype=np.float64)
        cols.append(x)
    return np.stack(cols, axis=1)[_by_tag(frame)]


def _velocities(frame: molpy.Frame) -> np.ndarray:
    v = np.stack([_columns(frame, k) for k in ("vx", "vy", "vz")], axis=1)
    return v[_by_tag(frame)]


def _momentum_size(frame: molpy.Frame) -> float:
    """|m v| over all atoms: their independent roundings add in quadrature."""
    return float(np.linalg.norm(_columns(frame, "mass")[:, None] * _velocities(frame)))


@needs_cuda
class TestCudaNoseHooverNvt:
    def test_langevin_and_nose_hoover_both_accepted(self) -> None:
        """The thermostat slot is plural on both devices."""
        sim = _lj_md("cuda")
        sim.set_integrator(VelocityVerlet(0.002))
        sim.set_thermostat(NoseHoover(50.0, 0.05, 0.002))
        sim.set_thermostat(Langevin(50.0, 50.0, 0.1, 0.002, 11))
        frame = _ar_frame(3.8, 60.0)
        sim.run(frame, 10)
        assert math.isfinite(_temperature(frame))


@needs_cuda
class TestCudaInitVelocity:
    def test_seeds_the_target_temperature_with_zero_momentum(self) -> None:
        """InitVelocity on MD(device="cuda") replaces the frame's velocities
        before step 0: a zero-velocity box leaves a zero-step run at the
        seeded temperature (3N-3 DOF) with no net momentum."""
        frame = _ar_frame(3.8, 1.0)
        for key in ("vx", "vy", "vz"):
            frame["atoms"][key] = np.zeros(_SIDE**3)
        sim = _lj_md("cuda")
        sim.set_integrator(VelocityVerlet(0.002))
        sim.set_observer(InitVelocity(120.0, 5))
        sim.run(frame, 0)
        assert _temperature(frame) == pytest.approx(120.0, rel=1e-6)
        m = _columns(frame, "mass")
        bound = tolerance("cuda", 1e-9, _momentum_size(frame), "integration")
        for key in ("vx", "vy", "vz"):
            assert abs(float(np.sum(m * _columns(frame, key)))) < bound


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_set_run_span_spans_chunked_runs(device: str) -> None:
    """An explicit span over 50 steps run as two chunks of 25 heats less
    by the first chunk's end than a 25-step span does, and the second
    chunk continues the ramp to the same end as one 50-step run."""
    if device == "cuda" and not _HAS_CUDA_MD:
        pytest.skip("needs ATV_BUILD_CUDA")

    def npt_md() -> MD:
        sim = _lj_md(device)
        sim.set_integrator(NoseHooverNH(10.0, 0.06, 0.0, 100.0, 0.004, T_stop=1000.0))
        return sim

    long_frame, short_frame = _ar_frame(3.8, 10.0), _ar_frame(3.8, 10.0)
    once_frame = _ar_frame(3.8, 10.0)
    long_span = npt_md()
    long_span.set_run_span(0, 50)
    long_span.run(long_frame, 25)
    npt_md().run(short_frame, 25)
    assert _temperature(long_frame) < _temperature(short_frame)
    long_span.run(long_frame, 25)  # continuation finishes the span
    npt_md().run(once_frame, 50)
    np.testing.assert_allclose(_velocities(long_frame), _velocities(once_frame), rtol=0, atol=1e-10)


def _seeded_md(device: str) -> MD:
    sim = _lj_md(device)
    sim.set_integrator(VelocityVerlet(0.002))
    sim.set_observer(InitVelocity(120.0, 5))
    return sim


def _resting_frame(order: np.ndarray | None = None) -> molpy.Frame:
    """The 3.8 Å Ar box at rest; with ``order``, rows permuted and tagged
    so that tag ``k + 1`` is the same lattice site in every order."""
    frame = _ar_frame(3.8, 1.0)
    n = _SIDE**3
    for key in ("vx", "vy", "vz"):
        frame["atoms"][key] = np.zeros(n)
    if order is not None:
        atoms = frame["atoms"]
        for key in ("x", "y", "z"):
            atoms[key] = np.ascontiguousarray(_columns(frame, key)[order])
        atoms.insert("tag", (order + 1).astype(np.int32))
    return frame


@needs_cuda
def test_same_seed_draws_the_same_velocities_on_both_devices() -> None:
    """InitVelocity(T, seed) gives every atom the same velocity on the CPU
    and on CUDA: one draw, keyed by tag."""
    v = {}
    for device in ("cpu", "cuda"):
        frame = _resting_frame()
        _seeded_md(device).run(frame, 0)
        v[device] = _velocities(frame)
    # The draw, the removed drift and the rescaling round once each.
    largest = np.abs(v["cpu"]).max()
    atol = tolerance("cuda", 1e-12 * largest, 3 * largest, "integration")
    np.testing.assert_allclose(v["cuda"], v["cpu"], rtol=0, atol=atol)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_draw_follows_the_tags_not_the_rows(device: str) -> None:
    """Rows in another order, same tags: the same velocity per tag."""
    if device == "cuda" and not _HAS_CUDA_MD:
        pytest.skip("needs ATV_BUILD_CUDA")
    n = _SIDE**3
    order = np.random.default_rng(3).permutation(n)
    ordered, shuffled = _resting_frame(np.arange(n)), _resting_frame(order)
    _seeded_md(device).run(ordered, 0)
    _seeded_md(device).run(shuffled, 0)
    want = _velocities(ordered)  # the COM sum order differs: rounding
    np.testing.assert_allclose(_velocities(shuffled), want, rtol=0, atol=1e-13 * np.abs(want).max())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_frame_in_other_units_continues_its_trajectory(device: str) -> None:
    """The Frame is in ``real``, the run in ``metal``: each run() converts in
    and out, which is not bitwise, and still extends one trajectory (the
    Nosé–Hoover chain is not restarted); an edit between runs is used."""
    if device == "cuda" and not _HAS_CUDA_MD:
        pytest.skip("needs ATV_BUILD_CUDA")

    def nvt_md() -> MD:
        sim = _lj_md(device)
        sim.set_integrator(VelocityVerlet(0.004))
        sim.set_thermostat(NoseHoover(50.0, 0.05, 0.004))
        return sim

    def real_frame() -> molpy.Frame:
        return units.convert(_ar_frame(3.8, 200.0), "real")

    chunked, once = real_frame(), real_frame()
    sim = nvt_md()
    for _ in range(4):
        sim.run(chunked, 10)
    nvt_md().run(once, 40)
    assert chunked.meta["units_style"] == "real"
    np.testing.assert_allclose(_velocities(chunked), _velocities(once), rtol=0, atol=1e-13)

    for key in ("vx", "vy", "vz"):
        chunked["atoms"][key] = 0.5 * _columns(chunked, key)
    edited = _velocities(chunked)
    sim.run(chunked, 0)
    np.testing.assert_allclose(_velocities(chunked), edited, rtol=1e-12, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_velocities_are_drawn_once_per_trajectory(device: str) -> None:
    """The draw happens when a trajectory starts (LAMMPS ``velocity
    create`` once): a continued run() keeps the trajectory's velocities,
    and velocities edited between runs are the ones the next run uses."""
    if device == "cuda" and not _HAS_CUDA_MD:
        pytest.skip("needs ATV_BUILD_CUDA")
    chunked, once = _resting_frame(), _resting_frame()
    sim = _seeded_md(device)
    sim.run(chunked, 10)
    sim.run(chunked, 10)
    _seeded_md(device).run(once, 20)
    np.testing.assert_allclose(_velocities(chunked), _velocities(once), rtol=0, atol=1e-12)

    for key in ("vx", "vy", "vz"):
        chunked["atoms"][key] = 0.5 * _columns(chunked, key)
    edited = _velocities(chunked)
    sim.run(chunked, 0)
    np.testing.assert_allclose(_velocities(chunked), edited, rtol=0, atol=0)


@needs_cuda
class TestCudaNoseHooverNh:
    def test_t_stop_ramp_heats_over_the_first_run(self) -> None:
        """T_stop ramps the setpoint across the first run's span (as on
        CPU); T_stop == T_target holds it. Near-rigid cell (τ_P = 1e5 fs)."""
        flat_frame, ramp_frame = _ar_frame(3.8, 10.0), _ar_frame(3.8, 10.0)
        flat = _lj_md("cuda")
        flat.set_integrator(NoseHooverNH(10.0, 0.06, 0.0, 100.0, 0.004, T_stop=10.0))
        flat.run(flat_frame, 25)
        ramp = _lj_md("cuda")
        ramp.set_integrator(NoseHooverNH(10.0, 0.06, 0.0, 100.0, 0.004, T_stop=1000.0))
        ramp.run(ramp_frame, 25)
        assert _temperature(ramp_frame) > _temperature(flat_frame)

    def test_couple_axis_freezes_z(self) -> None:
        frame = _ar_frame(3.5, 50.0)
        lz = float(np.asarray(frame.box.lengths)[2])
        lx = float(np.asarray(frame.box.lengths)[0])
        sim = _lj_md("cuda")
        sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.5, 0.002, couple_axis=(True, True, False)))
        sim.run(frame, 50)
        lengths = np.asarray(frame.box.lengths, dtype=np.float64)
        assert lengths[2] == lz
        assert lengths[0] != lx


# ── CPU ↔ CUDA one-step parity ──────────────────────────────────────

#: Same state, same parameters, one step: the two backends differ only in
#: summation order (FP64 arithmetic), so 1e-9 relative is generous.
_RTOL = 1e-9
_ATOL_X = 1e-10  # [Å]
_ATOL_V = 1e-9  # [Å/ps]


def _bond_terms(frame: molpy.Frame, charge: float = 0.0) -> tuple[float, float, float]:
    """Magnitudes of one nearest-neighbour bond of the simple cubic lattice:
    energy [eV], first [eV/Å] and second [eV/Å²] derivative. An atom has six
    such neighbours, a cell three bonds per atom."""
    r = float(np.asarray(frame.box.lengths)[0]) / _SIDE
    s6 = (_SIG / r) ** 6
    coulomb = _COULOMB * charge**2
    energy = 4 * _EPS * (s6 + 1) * s6 + coulomb / r
    slope = 24 * _EPS * (2 * s6 + 1) * s6 / r + coulomb / r**2
    curvature = abs(4 * _EPS * (156 * s6 - 42) * s6) / r**2 + 2 * coulomb / r**3
    return energy, slope, curvature


def _state_bounds(
    device: str, frame: molpy.Frame, steps: int, charge: float = 0.0, pairs_at_cutoff: int = 0
) -> tuple[float, float]:
    """Position and velocity bounds after ``steps`` steps of 2 fs [Å, Å/ps].

    The second derivatives of the neighbours carry the FP32 coordinate errors
    into the force. Each of ``pairs_at_cutoff`` pairs passes within one
    rounding of the cutoff at one evaluation, where one device still counts
    the truncated force and the other does not.
    """
    edge = float(np.asarray(frame.box.lengths)[0])
    _, slope, curvature = _bond_terms(frame, charge)
    dx, dv = motion_tolerance(
        device,
        steps,
        0.002,
        stiffness=6 * curvature,
        force=6 * slope,
        mass=_MASS * _MVV2E,
        extent=edge,
        speed=np.abs(_velocities(frame)).max(),
    )
    if narrowed(device):
        s6 = (_SIG / _CUTOFF) ** 6
        kick = pairs_at_cutoff * 24 * _EPS * (1 - 2 * s6) * s6 / _CUTOFF / (_MASS * _MVV2E) * 0.002
        dv += kick
        dx += kick * steps * 0.002
    return max(_ATOL_X, dx), max(_ATOL_V, dv)


def _box_bounds(device: str, frame: molpy.Frame, steps: int, charge: float = 0.0) -> tuple[float, float]:
    """Bounds of a barostatted cell, (N + 1) k_B 50 K (0.2 ps)² its mass:
    relative edge, conserved energy [eV]. Zero in FP64.

    The pair terms of the lattice are equal and round alike, so their errors
    add up over the N bonds of an axis; the coordinate errors are independent
    and add in quadrature. The virial drives the strain rate over the run, the
    strain follows it.
    """
    n = _SIDE**3
    edge = float(np.asarray(frame.box.lengths)[0])
    r = edge / _SIDE
    energy, slope, curvature = _bond_terms(frame, charge)
    virial = tolerance(device, 0.0, n * slope * r + math.sqrt(n) * (curvature * r + slope) * edge)
    strain = virial / ((n + 1) * _KB * 50.0 * 0.2**2) * (steps * 0.002) ** 2
    # s^12 rounds six times; the energy moves with the bond as slope.
    conserved = tolerance(device, 0.0, 3 * n * 6 * energy + math.sqrt(3 * n) * slope * edge)
    return strain, conserved


def _assert_same_state(
    cpu_frame, cuda_frame, *, box: bool, steps: int, device: str = "cuda", pairs_at_cutoff: int = 0
) -> None:
    atol_x, atol_v = _state_bounds(device, cpu_frame, steps, pairs_at_cutoff=pairs_at_cutoff)
    strain = _box_bounds(device, cpu_frame, steps)[0] if box else 0.0
    # The positions scale with the cell, the velocities against its strain rate.
    atol_x += strain * float(np.asarray(cpu_frame.box.lengths)[0])
    atol_v += strain / (steps * 0.002) * np.abs(_velocities(cpu_frame)).max()
    np.testing.assert_allclose(_unwrapped(cuda_frame), _unwrapped(cpu_frame), rtol=_RTOL, atol=atol_x)
    np.testing.assert_allclose(_velocities(cuda_frame), _velocities(cpu_frame), rtol=_RTOL, atol=atol_v)
    if box:
        np.testing.assert_allclose(
            np.asarray(cuda_frame.box.lengths),
            np.asarray(cpu_frame.box.lengths),
            rtol=max(1e-12, strain),
        )


def _two_species(frame: molpy.Frame) -> molpy.Frame:
    """Relabel every other atom type 2 (same LJ), so a group is a strict
    subset; the type-2 atoms get a drift along x so a COM bias matters."""
    old = frame["atoms"]
    n = np.asarray(old["x"]).size
    types = np.where(np.arange(n) % 2 == 0, 1, 2).astype(np.uint32)
    vx = np.asarray(old["vx"], dtype=np.float64).copy()
    vx[types == 2] += 5.0  # [Å/ps]
    atoms = molpy.Block()
    for key in old:
        if key == "type_id":
            atoms.insert(key, types)
        elif key == "vx":
            atoms.insert(key, vx)
        else:
            atoms.insert(key, np.asarray(old[key]).copy())
    frame["atoms"] = atoms
    return frame


def _group_momentum(frame: molpy.Frame, t: int) -> np.ndarray:
    atoms = frame["atoms"]
    sel = np.asarray(atoms["type_id"]) == t
    m = _columns(frame, "mass")[sel]
    v = np.stack([_columns(frame, k)[sel] for k in ("vx", "vy", "vz")], axis=1)
    return (m[:, None] * v).sum(axis=0)


@needs_cuda
class TestCudaCsvr:
    @pytest.mark.parametrize("group", [False, True])
    def test_split_run_preserves_noise_clock_and_bath(self, group):
        reference = None
        for device in ("cpu", "cuda"):
            # A step kicks a velocity twice and rescales it: three roundings.
            roundings = tolerance(device, 0.0, 3 * 17, "integration")
            for chunks in ((17,), (5, 1, 11)):
                frame = _two_species(_ar_frame(3.8, 120.0))
                frame["atoms"].insert("tag", np.arange(1, _SIDE**3 + 1, dtype=np.int32))
                initial = _velocities(frame).copy()
                momentum = _group_momentum(frame, 2)
                sim = MD(device=device, units="metal")
                sim.set_neighbor(NeighborList(_CUTOFF, _SKIN))
                sim.set_evaluator(LJCut(0.0, _SIG, _CUTOFF))
                sim.set_integrator(VelocityVerlet(0.002))
                options = {"types": [2], "bias": "com"} if group else {}
                sim.set_thermostat(CSVR(40.0, 0.01, 0.002, 11, **options))
                sim.enable_profiling()
                for steps in chunks:
                    sim.run(frame, steps)
                assert sim.profile()["steps"] == 17
                velocity = _velocities(frame)
                if group:
                    np.testing.assert_array_equal(velocity[::2], initial[::2])
                    atol = roundings * _momentum_size(frame)
                    np.testing.assert_allclose(_group_momentum(frame, 2), momentum, rtol=1e-9, atol=atol)
                for key in ("fx", "fy", "fz"):
                    np.testing.assert_array_equal(_columns(frame, key), 0)
                np.testing.assert_array_equal(frame.meta["stress"], 0)
                assert frame.meta["energy"] == 0
                kinetic = 0.5 * _MASS * _MVV2E * np.sum(velocity**2)
                state = (
                    _unwrapped(frame),
                    velocity,
                    kinetic,
                    frame.meta["thermostat_energy"],
                    frame.meta["conserved"],
                )
                if reference is None:
                    reference = state
                speed = np.abs(velocity).max()
                edge = float(np.asarray(frame.box.lengths)[0])
                energy = _MASS * _MVV2E * np.sum(initial**2)
                scales = (speed * 17 * 0.002 + edge, speed, energy, energy, energy)
                for value, expected, scale in zip(state, reference, scales, strict=True):
                    np.testing.assert_allclose(value, expected, rtol=1e-9, atol=roundings * scale)

    @pytest.mark.parametrize("steps", [1, 5])
    def test_global_parity(self, steps: int) -> None:
        """Same seed, same state: the CPU and CUDA thermostats draw the same
        randoms (core/csvr.h) and rescale identically. Its own dt (99 fs) is
        replaced by the integrator's 2 fs on both devices."""
        frames = {}
        for device in ("cpu", "cuda"):
            frame = _ar_frame(3.8, 120.0)
            sim = _lj_md(device)
            sim.set_integrator(VelocityVerlet(0.002))
            sim.set_thermostat(CSVR(40.0, 0.01, 0.099, 11))
            sim.run(frame, steps)
            frames[device] = frame
        before = _ar_frame(3.8, 120.0)
        assert not np.allclose(_velocities(frames["cpu"]), _velocities(before))
        # At step 2 atoms 52 and 195 are 8.5000006 Å apart, 6e-7 Å outside the cutoff.
        _assert_same_state(frames["cpu"], frames["cuda"], box=False, steps=steps, pairs_at_cutoff=int(steps > 2))
        # Each step books the kinetic energy it removes: sum m v dv, independent per atom.
        _, dv = _state_bounds("cuda", before, steps, pairs_at_cutoff=int(steps > 2))
        atol = steps * _MVV2E * _momentum_size(before) * dv if narrowed("cuda") else 0.0
        np.testing.assert_allclose(
            frames["cuda"].meta["thermostat_energy"],
            frames["cpu"].meta["thermostat_energy"],
            rtol=1e-9,
            atol=atol,
        )

    @pytest.mark.parametrize("steps", [1, 5])
    def test_species_groups_with_com_bias_parity(self, steps: int) -> None:
        """Two CSVR instances, one per type, each with the COM bias and its
        own seed: CPU and CUDA agree."""
        frames = {}
        for device in ("cpu", "cuda"):
            frame = _two_species(_ar_frame(3.8, 120.0))
            sim = _lj_md(device)
            sim.set_integrator(VelocityVerlet(0.002))
            sim.set_thermostat(CSVR(40.0, 0.01, 0.002, 11, types=[1], bias="com"))
            sim.set_thermostat(CSVR(60.0, 0.01, 0.002, 12, types=[2], bias="com"))
            sim.run(frame, steps)
            frames[device] = frame
        _assert_same_state(frames["cpu"], frames["cuda"], box=False, steps=steps)

    def test_com_bias_keeps_the_group_drift(self) -> None:
        """A strongly coupled (τ = 1 fs) COM-biased thermostat on the drifting
        species leaves that species' momentum to the forces alone: with the
        same forces (one step, same state) the type-2 momentum after the step
        matches an unthermostatted NVE step, while its peculiar KE moved."""
        momenta = {}
        for label, thermostat in (
            ("nve", None),
            ("csvr", CSVR(10.0, 0.001, 0.002, 5, types=[2], bias="com")),
        ):
            frame = _two_species(_ar_frame(3.8, 120.0))
            sim = _lj_md("cuda")
            sim.set_integrator(VelocityVerlet(0.002))
            if thermostat is not None:
                sim.set_thermostat(thermostat)
            sim.run(frame, 1)
            momenta[label] = (_group_momentum(frame, 2), _group_momentum(frame, 1))
            momenta[label + "_v"] = _velocities(frame)
        # Removing the drift, scaling and restoring it round a velocity three times.
        atol = tolerance("cuda", 1e-10, 3 * _momentum_size(frame), "integration")
        np.testing.assert_allclose(momenta["csvr"][0], momenta["nve"][0], rtol=1e-10, atol=atol)
        # The other species is not touched at all.
        np.testing.assert_allclose(momenta["csvr"][1], momenta["nve"][1], rtol=1e-12, atol=1e-12)
        assert not np.allclose(momenta["csvr_v"], momenta["nve_v"])


@needs_cuda
class TestCpuCudaParity:
    @pytest.mark.parametrize("steps", [1, 5])
    def test_nose_hoover_nvt(self, steps: int) -> None:
        """The thermostat's own dt (99 fs) is replaced by the integrator's
        2 fs on both devices — a mismatch would show here at once."""
        frames = {}
        for device in ("cpu", "cuda"):
            frame = _ar_frame(3.8, 120.0)
            sim = _lj_md(device)
            sim.set_integrator(VelocityVerlet(0.002))
            sim.set_thermostat(NoseHoover(40.0, 0.03, 0.099))
            sim.run(frame, steps)
            frames[device] = frame
        before = _ar_frame(3.8, 120.0)
        assert not np.allclose(_velocities(frames["cpu"]), _velocities(before))
        _assert_same_state(frames["cpu"], frames["cuda"], box=False, steps=steps)

    @pytest.mark.parametrize("steps", [1, 5])
    def test_nose_hoover_nh(self, steps: int) -> None:
        frames = {}
        for device in ("cpu", "cuda"):
            frame = _ar_frame(3.5, 50.0)
            sim = _lj_md(device)
            sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.2, 0.002, drag=0.1, mtchain=4))
            sim.run(frame, steps)
            frames[device] = frame
        v0 = _ar_frame(3.5, 50.0).box.volume()
        assert frames["cpu"].box.volume() != v0
        _assert_same_state(frames["cpu"], frames["cuda"], box=True, steps=steps)
        np.testing.assert_allclose(
            frames["cuda"].meta["conserved"],
            frames["cpu"].meta["conserved"],
            rtol=1e-9,
            atol=_box_bounds("cuda", frames["cpu"], steps)[1],
        )

    @needs_kspace
    def test_nose_hoover_nh_pppm(self) -> None:
        """One NPT step with the PPPM virial in the pressure. The two PPPM
        implementations share the LAMMPS stencil and Green's function; the
        bound is their reciprocal-force agreement, not round-off."""
        from atomiverse.longrange import CoulLong, KSpacePPPM

        alpha = 3.5 / _CUTOFF
        frames = {}
        for device in ("cpu", "cuda"):
            frame = _ar_frame(3.5, 50.0, charge=0.5)
            sim = _lj_md(device)
            sim.set_evaluator(CoulLong(alpha, _CUTOFF))
            sim.set_evaluator(KSpacePPPM(alpha, 1.0, 5))
            sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.2, 0.002))
            sim.run(frame, 1)
            frames[device] = frame
        dx, dv = _state_bounds("cuda", frames["cpu"], 1, charge=0.5)
        strain, _ = _box_bounds("cuda", frames["cpu"], 1, charge=0.5)
        dx += strain * float(np.asarray(frames["cpu"].box.lengths)[0])
        dv += strain / 0.002 * np.abs(_velocities(frames["cpu"])).max()
        np.testing.assert_allclose(_unwrapped(frames["cuda"]), _unwrapped(frames["cpu"]), rtol=0, atol=max(1e-8, dx))
        np.testing.assert_allclose(_velocities(frames["cuda"]), _velocities(frames["cpu"]), rtol=0, atol=dv)
        np.testing.assert_allclose(
            np.asarray(frames["cuda"].box.lengths),
            np.asarray(frames["cpu"].box.lengths),
            rtol=max(1e-9, strain),
        )


# ── refusals ────────────────────────────────────────────────────────

_DEVICES = ["cpu", pytest.param("cuda", marks=needs_cuda)]


@pytest.mark.parametrize("device", _DEVICES)
class TestNptRefusesASecondThermostatOrBarostat:
    def test_thermostat_after_npt(self, device: str) -> None:
        sim = _lj_md(device)
        sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.5, 0.002))
        with pytest.raises(ValueError, match="already thermostats"):
            sim.set_thermostat(NoseHoover(50.0, 0.1, 0.002))

    def test_npt_after_thermostat(self, device: str) -> None:
        sim = _lj_md(device)
        sim.set_thermostat(NoseHoover(50.0, 0.1, 0.002))
        with pytest.raises(ValueError, match="do not also set a thermostat"):
            sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.5, 0.002))

    def test_barostat_after_npt(self, device: str) -> None:
        sim = _lj_md(device)
        sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.5, 0.002))
        with pytest.raises(ValueError, match="already barostats"):
            sim.set_barostat(BerendsenBarostat(0.0, 0.5, 0.002))

    def test_npt_after_barostat(self, device: str) -> None:
        sim = _lj_md(device)
        sim.set_barostat(BerendsenBarostat(0.0, 0.5, 0.002))
        with pytest.raises(ValueError, match="barostat"):
            sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.5, 0.002))


@pytest.mark.parametrize("device", _DEVICES)
class TestNphTakesAnOutsideThermostat:
    """LAMMPS `fix nph` + `fix temp/csvr`: tau_T = 0 barostats only."""

    def test_order_of_setting_does_not_matter(self, device: str) -> None:
        frames = []
        for thermostat_first in (False, True):
            sim = _lj_md(device)
            integrator = NoseHooverNH(0.0, 0.0, 0.0, 0.5, 0.002)
            thermostat = NoseHoover(50.0, 0.1, 0.002)
            if thermostat_first:
                sim.set_thermostat(thermostat)
                sim.set_integrator(integrator)
            else:
                sim.set_integrator(integrator)
                sim.set_thermostat(thermostat)
            frames.append(_ar_frame(3.5, 120.0))
            sim.run(frames[-1], 5)
        assert frames[0].box.volume() > _ar_frame(3.5, 120.0).box.volume()
        _assert_same_state(*frames, box=True, steps=5, device=device)

    def test_barostat_after_nph(self, device: str) -> None:
        sim = _lj_md(device)
        sim.set_integrator(NoseHooverNH(0.0, 0.0, 0.0, 0.5, 0.002))
        with pytest.raises(ValueError, match="already barostats"):
            sim.set_barostat(BerendsenBarostat(0.0, 0.5, 0.002))

    def test_nose_hoover_beside_nvt_sllod(self, device: str) -> None:
        sim = _lj_md(device)
        sim.set_integrator(NvtSllod(50.0, 0.1, 0.002, 0.001, 0))
        with pytest.raises(ValueError, match="NvtSllod already thermostats"):
            sim.set_thermostat(NoseHoover(50.0, 0.1, 0.002))


@needs_cuda
class TestCudaRefusals:
    def test_csvr_group_must_select_atoms(self) -> None:
        sim = _lj_md("cuda")
        sim.set_integrator(VelocityVerlet(0.002))
        sim.set_thermostat(CSVR(50.0, 0.1, 0.002, 3, types=[9]))
        with pytest.raises(RuntimeError, match="selects no atoms"):
            sim.run(_ar_frame(3.8, 50.0), 1)

    def test_csvr_bias_is_named(self) -> None:
        with pytest.raises(ValueError, match="'none' or 'com'"):
            CSVR(50.0, 0.1, 0.002, 3, bias="vcm")

    def test_parrinello_rahman_names_the_alternatives(self) -> None:
        sim = _lj_md("cuda")
        with pytest.raises(ValueError, match="NoseHooverNH"):
            sim.set_integrator(ParrinelloRahmanNPT(50.0, 0.0, 0.1, 0.5, 0.002))

    def test_triclinic_npt_is_refused_with_a_how_to(self) -> None:
        sim = _lj_md("cuda")
        sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.5, 0.002))
        frame = _ar_frame(3.8, 50.0, tilt=1.0)
        with pytest.raises(RuntimeError, match=r"(?s)triclinic.*orthorhombic"):
            sim.run(frame, 1)

    def test_bad_nose_hoover_parameters(self) -> None:
        sim = _lj_md("cuda")
        with pytest.raises(ValueError, match="must be finite and > 0"):
            sim.set_thermostat(NoseHoover(0.0, 0.1, 0.002))

    def test_set_run_span_needs_a_ramp_owner(self) -> None:
        sim = _lj_md("cuda")
        sim.set_integrator(VelocityVerlet(0.002))
        sim.set_thermostat(NoseHoover(50.0, 0.1, 0.002))
        with pytest.raises(RuntimeError, match="Langevin thermostat or a NoseHooverNH"):
            sim.set_run_span(0, 100)

    def test_second_integrator_is_refused(self) -> None:
        sim = _lj_md("cuda")
        sim.set_integrator(VelocityVerlet(0.002))
        with pytest.raises(ValueError, match="set_integrator already configured"):
            sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.5, 0.002))


@pytest.mark.parametrize("device", _DEVICES)
class TestNvtTakesAnOutsideBarostat:
    """LAMMPS `fix nvt` (NoseHooverNH, tau_P = 0) thermostats only."""

    def test_barostat_beside_nvt_expands_a_compressed_box(self, device: str) -> None:
        sim = _lj_md(device)
        sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.0, 0.002))
        sim.set_barostat(BerendsenBarostat(0.0, 0.5, 0.002, bulk_modulus=1.0e4))
        frame = _ar_frame(3.5, 50.0)
        volume = frame.box.volume()
        sim.run(frame, 5)
        assert frame.box.volume() > volume

    def test_thermostat_after_nvt(self, device: str) -> None:
        sim = _lj_md(device)
        sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.0, 0.002))
        with pytest.raises(ValueError, match="already thermostats"):
            sim.set_thermostat(NoseHoover(50.0, 0.1, 0.002))

    def test_nvt_after_thermostat(self, device: str) -> None:
        sim = _lj_md(device)
        sim.set_thermostat(NoseHoover(50.0, 0.1, 0.002))
        with pytest.raises(ValueError, match="thermostats"):
            sim.set_integrator(NoseHooverNH(50.0, 0.1, 0.0, 0.0, 0.002))
