"""Local MD registration and force lifetime for massless sites."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from atomiverse.md import MD, FixEfield, FixWallLJ93, VirtualSites
from atomiverse.md.integrator import VelocityVerlet


def system(masses=(16.0, 1.0, 1.0, 0.0), charged=True):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(32.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
    atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
    atoms.insert("mass", np.array(masses))
    if charged:
        atoms.insert("charge", np.array([0.0, 0.0, 0.0, 1.0]))
    atoms.insert("x", np.array([10.0, 11.0, 11.0, 0.0]))
    atoms.insert("y", np.array([10.0, 11.0, 9.0, 0.0]))
    atoms.insert("z", np.full(4, 10.0))
    frame["atoms"] = atoms
    sim = MD(device="cpu", units="metal")
    sim.set_integrator(VelocityVerlet(0.0001))
    sites = VirtualSites()
    sites.add_weighted3(4, 1, 2, 3, 0.5)
    return frame, sim, sites


@pytest.mark.parametrize("first", [True, False])
def test_run_partitions_before_first_kick_and_on_continuation(first):
    frame, sim, sites = system()
    if first:
        sim.set_observer(sites)
    sim.on("post_force").add(FixEfield(1.0, 0.0, 0.0))
    if not first:
        sim.set_observer(sites)
    sites.add_weighted3(5, 1, 2, 3, 0.5)
    del sites
    for steps in (0, 1):
        sim.run(frame, steps)
        np.testing.assert_array_equal(frame["atoms"]["fx"], [0.5, 0.25, 0.25, 0.0])
    with pytest.raises(RuntimeError, match="already run"):
        sim.set_observer(FixWallLJ93(0, -1, 6, 0.01, 3.0, 12.0))


def test_run_requires_field_charge():
    frame, sim, sites = system(charged=False)
    sim.set_observer(sites)
    sim.on("post_force").add(FixEfield(1.0, 0.0, 0.0))
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(frame, 0)


@pytest.mark.parametrize("masses", [(16.0, 1.0, 1.0, 1.0), (0.0, 1.0, 1.0, 0.0)])
def test_run_rejects_invalid_site_or_parent_mass(masses):
    frame, sim, sites = system(masses)
    sim.set_evaluator(FixEfield(1.0, 0.0, 0.0))
    sim.set_observer(sites)
    with pytest.raises(ValueError, match="site masses"):
        sim.run(frame, 0)


def test_set_observer_requires_one_table():
    _, sim, sites = system()
    sim.set_observer(sites)
    with pytest.raises(ValueError, match="one table"):
        sim.set_observer(sites)
    with pytest.raises(ValueError, match="post_force"):
        sim.on("pre_force").add(FixEfield(1.0, 0.0, 0.0))


def test_phase_builder_keeps_driver_alive():
    builder = MD(device="cpu", units="metal").on("post_force")
    builder.add(FixEfield(1.0, 0.0, 0.0))
