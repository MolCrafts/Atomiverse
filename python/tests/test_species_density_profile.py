"""Planar number densities from the exact electrode-observables layer pin."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse.md import MD, FixGravity, SpeciesDensityProfile
from atomiverse.md.integrator import VelocityVerlet


def slab(lx, moved_z):
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 7, dtype=np.int32))
    atoms.insert("type_id", np.array([7, 7, 7, 2, 7, 3], dtype=np.uint32))
    atoms.insert("mass", np.ones(6))
    atoms.insert("x", np.arange(1.0, 7.0))
    atoms.insert("y", np.ones(6))
    atoms.insert("z", np.array([2.0, moved_z, 6.0, 5.0, 10.0, 8.0]))
    for axis in "xyz":
        atoms.insert("v" + axis, np.zeros(6))
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.ortho([lx, 10.0, 12.0])
    frame["atoms"] = atoms
    return frame


@pytest.fixture
def sim():
    driver = MD(device="cpu", units="metal")
    driver.set_integrator(VelocityVerlet(0.001))
    driver.set_evaluator(FixGravity(0, 0, 0, 1))
    return driver


def test_run_normalizes_each_sample_before_averaging(sim):
    profile = SpeciesDensityProfile(species_types=[7, 2], n_bins=4, z_min=2, z_max=10)
    assert profile.species_types == [7, 2]
    assert (profile.n_species, profile.n_bins, profile.dz) == (2, 4, 2)
    assert [profile.z_center(i) for i in range(4)] == [3, 5, 7, 9]
    assert profile.binned_counts == [0, 0]
    zeros = [[0.0] * 4] * 2
    assert profile.density == profile.mean_density == zeros
    sim.set_observer(profile)
    sim.run(slab(10, 3), 1)
    first = profile.density
    expected = np.array([[0.01, 0, 0.005, 0], [0, 0.005, 0, 0]])
    assert profile.n_samples == 1
    assert profile.binned_counts == [3, 1]
    assert profile.mean_density == pytest.approx(expected, rel=1e-12, abs=1e-14)

    sim.run(slab(20, 4), 1)
    assert profile.n_samples == 2
    assert profile.binned_counts == [3, 1]
    last = np.array([[0.0025, 0.0025, 0.0025, 0], [0, 0.0025, 0, 0]])
    mean = np.array([[0.00625, 0.00125, 0.00375, 0], [0, 0.00375, 0, 0]])
    assert profile.density == pytest.approx(last, rel=1e-12, abs=1e-14)
    saved_mean = profile.mean_density
    profile.reset()
    assert profile.n_samples == 0
    assert profile.mean_density == zeros
    assert profile.density == pytest.approx(last, rel=1e-12, abs=1e-14)
    assert profile.binned_counts == [3, 1]
    del profile, sim
    gc.collect()
    assert first == pytest.approx(expected, rel=1e-12, abs=1e-14)
    assert saved_mean == pytest.approx(mean, rel=1e-12, abs=1e-14)


def test_run_requires_type_id(sim):
    frame = slab(10, 3)
    atoms = frame["atoms"]
    del atoms["type_id"]
    frame["atoms"] = atoms
    sim.set_observer(SpeciesDensityProfile([7], 4, 2, 10))
    gc.collect()
    with pytest.raises((RuntimeError, ValueError), match=r"atoms\.type_id"):
        sim.run(frame, 1)


def test_set_observer_rejects_only_the_same_profile_instance(sim):
    first = SpeciesDensityProfile([7], 4, 2, 10)
    second = SpeciesDensityProfile([7], 4, 2, 10)
    sim.set_observer(first)
    with pytest.raises(ValueError, match="already registered"):
        sim.set_observer(first)
    sim.set_observer(second)
    sim.run(slab(10, 3), 1)
    assert first.n_samples == second.n_samples == 1
    assert first.binned_counts == second.binned_counts == [3]


def test_set_observer_rejects_cuda(sim):
    sim._device = "cuda"
    with pytest.raises(ValueError, match="local CPU"):
        sim.set_observer(SpeciesDensityProfile([7], 4, 2, 10))


@pytest.mark.parametrize("args", [([], 1, 0, 1), ([2, 2], 1, 0, 1), ([7], 1, 0, np.inf)])
def test_constructor_rejects_invalid_input(args):
    with pytest.raises(ValueError, match="SpeciesDensityProfile"):
        SpeciesDensityProfile(*args)


@pytest.mark.parametrize("index", [-1, 4])
def test_z_center_rejects_out_of_range(index):
    with pytest.raises(IndexError):
        SpeciesDensityProfile([7], 4, 2, 10).z_center(index)


@pytest.mark.parametrize("z,z_max,message", [(np.nan, 10, "finite.*z"), (3.0, 1e308, "bin volume")])
def test_run_rejects_invalid_planar_sample(sim, z, z_max, message):
    profile = SpeciesDensityProfile([7], 1, 2, z_max)
    sim.set_observer(profile)
    with pytest.raises(ValueError, match=rf"SpeciesDensityProfile.*{message}"):
        sim.run(slab(10, z), 1)
    assert profile.n_samples == 0
    assert profile.binned_counts == [0]
    assert profile.density == profile.mean_density == [[0.0]]
