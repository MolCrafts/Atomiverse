"""Planar Poisson profiles for two unit-width slabs (Jackson, ch. 1)."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as atv
from atomiverse._binding import _cpp
from atomiverse.md import MD, FixEfield, PotentialProfile
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"])
def device(request):
    return request.param


def test_set_observer_accepts_profile_subclass(device):
    class Slab(PotentialProfile):
        pass

    sim = MD(device=device, units="metal")
    assert sim.set_observer(Slab(20, 0, 20)) is sim


@pytest.fixture
def unboxed_capacitor():
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    atoms.insert("mass", np.ones(2))
    for key in ("x", "y"):
        atoms.insert(key, np.full(2, 5.0))
    atoms.insert("z", np.array([5.5, 14.5]))
    for key in ("vx", "vy", "vz"):
        atoms.insert(key, np.zeros(2))
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame["atoms"] = atoms
    return frame


@pytest.fixture
def capacitor(unboxed_capacitor):
    frame = unboxed_capacitor
    frame.box = molpy.Box.ortho([10.0, 10.0, 20.0])
    return frame


@pytest.mark.parametrize("style, gap", [("metal", 1.8095128179806), ("lj", 0.12566370614359174)])
def test_run_samples_uniform_slabs(capacitor, style, gap, device):
    capacitor.meta["units_style"] = style
    profile = PotentialProfile(n_bins=20, z_min=0.0, z_max=20.0)
    assert (profile.n_bins, profile.z_min, profile.z_max, profile.dz) == (20, 0, 20, 1)
    sim = MD(device=device, units=style)
    sim.set_integrator(VelocityVerlet(0.001))
    sim.set_evaluator(FixEfield(0.0, 0.0, 0.0))
    sim.set_observer(profile)

    z = np.arange(20) + 0.5
    left, right = z - 5, z - 14
    rho = np.zeros(20)
    rho[[5, 14]] = [0.01, -0.01]
    field = gap * (left.clip(0, 1) - right.clip(0, 1))
    psi = -gap * (left.clip(0) ** 2 - (left - 1).clip(0) ** 2 - right.clip(0) ** 2 + (right - 1).clip(0) ** 2) / 2
    assert [profile.z_center(i) for i in range(20)] == list(z)
    for sign in (1, -1):
        capacitor["atoms"].insert("charge", np.array([sign, -sign], dtype=float))
        sim.run(capacitor, 1)
        if sign == 1:
            snapshot = profile.psi
        else:
            del sim
            gc.collect()

        assert profile.rho == pytest.approx(sign * rho, abs=1e-12, rel=0)
        assert profile.field == pytest.approx(sign * field, abs=1e-12, rel=0)
        assert profile.field[9] == pytest.approx(sign * gap, abs=1e-14, rel=0)
        assert profile.psi == pytest.approx(sign * psi, abs=1e-12, rel=0)
        drop = pytest.approx(-9 * sign * gap, abs=1e-12, rel=0)
        assert profile.potential_drop == drop
        assert capacitor.meta["potential_drop"] == drop

    del profile
    assert snapshot == pytest.approx(psi, abs=1e-12, rel=0)


def test_run_requires_explicit_charges(capacitor, device):
    sim = MD(device=device, units="metal")
    sim.set_integrator(VelocityVerlet(0.001))
    # Use a force source that has no charge requirement of its own.
    sim.set_neighbor(NeighborList(3.0))
    sim.set_evaluator(atv.potentials.pair.LJCut(0.01, 1.0, 3.0))
    sim.set_observer(PotentialProfile(20, 0, 20))
    gc.collect()
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(capacitor, 1)
    capacitor["atoms"].insert("charge", np.zeros(2))
    sim.run(capacitor, 1)
    assert capacitor.meta["potential_drop"] == 0


def test_run_requires_box(unboxed_capacitor, device):
    frame = unboxed_capacitor
    frame["atoms"].insert("charge", np.array([1.0, -1.0]))
    sim = MD(device=device, units="metal")
    sim.set_integrator(VelocityVerlet(0.001))
    sim.set_evaluator(FixEfield(0.0, 0.0, 0.0))
    sim.set_observer(PotentialProfile(20, 0, 20))
    with pytest.raises(ValueError, match=r"PotentialProfile.*frame\.box"):
        sim.run(frame, 1)
    assert "potential_drop" not in frame.meta


@pytest.mark.parametrize(
    "args",
    [
        (0, 0, 20),
        (-1, 0, 20),
        (20, 5, 5),
        (20, 6, 5),
        (20, -np.inf, 0),
        (20, 0, np.inf),
        (20, np.nan, 20),
        (20, -1e308, 1e308),
        (20, 0, 5e-324),
    ],
)
def test_constructor_rejects_invalid_bins(args):
    with pytest.raises(ValueError, match="PotentialProfile"):
        PotentialProfile(*args)


def test_run_publishes_last_window_and_tracks_box_edits(capacitor, device):
    # real and metal use the same charge, length and voltage units but
    # different energy scales. The observer converts field and voltage.
    capacitor.meta["units_style"] = "real"
    capacitor["atoms"].insert("charge", np.array([1.0, -1.0]))
    full = PotentialProfile(20, 0, 20)
    left = PotentialProfile(3, 5, 8)
    sim = MD(device=device, units="metal")
    sim.set_integrator(VelocityVerlet(0.001))
    sim.set_evaluator(FixEfield(0.0, 0.0, 0.0))
    sim.set_observer(full).set_observer(left)
    sim.run(capacitor, 0)
    assert "potential_drop" not in capacitor.meta
    for width in (10.0, 20.0):
        capacitor.box = molpy.Box.ortho([width, 10.0, 20.0])
        sim.run(capacitor, 2)
        gap = 1.8095128179806 * 10 / width
        assert full.potential_drop == pytest.approx(-9 * gap, abs=1e-12, rel=0)
        assert left.field[1] == pytest.approx(gap, abs=1e-14, rel=0)
        drop = pytest.approx(-2.5 * gap, abs=1e-12, rel=0)
        assert left.potential_drop == drop
        assert capacitor.meta["potential_drop"] == drop


@pytest.mark.parametrize(
    "tilt,z,z_max,message",
    [
        (1.0, 5.5, 20.0, "orthorhombic"),
        (0.0, np.nan, 20.0, "finite.*z"),
        (0.0, 5.5, 1e308, "bin volume"),
    ],
)
def test_run_rejects_invalid_planar_sample(capacitor, tilt, z, z_max, message):
    if tilt:
        capacitor.box = molpy.Box.from_lengths_tilts([10, 10, 20], [0, tilt, 0])
    capacitor["atoms"].insert("z", np.array([z, 14.5]))
    capacitor["atoms"].insert("charge", np.array([1.0, -1.0]))
    sim = MD(device="cpu", units="metal")
    sim.set_integrator(VelocityVerlet(0.001))
    sim.set_evaluator(FixEfield(0.0, 0.0, 0.0))
    sim.set_observer(PotentialProfile(1, 0, z_max))
    with pytest.raises(ValueError, match=rf"PotentialProfile.*{message}"):
        sim.run(capacitor, 1)
    assert "potential_drop" not in capacitor.meta
