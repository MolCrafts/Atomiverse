"""Public spring/self registration and continued Frame semantics."""

import gc

import numpy as np
import pytest
from _domains import skip_module_unless
from _precision import tolerance

skip_module_unless("ATV_BUILD_MD")

from atomiverse._binding import _cpp
from atomiverse.md import MD, FixSpringSelf
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList


def test_device_selection():
    assert FixSpringSelf(1, device="cpu").device == "cpu"
    with pytest.raises(ValueError, match="Unknown device"):
        FixSpringSelf(1, device="unknown")


@pytest.fixture(params=["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"])
def device(request):
    return request.param


def test_constructor_and_ownership(device):
    with pytest.raises(ValueError, match="K must be finite and positive"):
        FixSpringSelf(0, device=device)
    spring = FixSpringSelf(K=2, direction="yz", type_id=1, device=device)
    assert spring.device == device
    with pytest.raises(AttributeError):
        spring.last_energy = 4
    first = MD(device=device, units="lj")
    second = MD(device=device, units="lj")
    first.set_evaluator(spring)
    for driver in (first, second):
        with pytest.raises(ValueError, match="already attached"):
            driver.set_evaluator(spring)
    del first
    gc.collect()
    second.set_evaluator(spring)


def test_run_same_frame_keeps_origins_and_new_frame_resets(argon_frame, device):
    sim = MD(device=device, units="lj")
    sim.set_integrator(VelocityVerlet(0.001))
    spring = FixSpringSelf(2, "x", type_id=1, device=device)
    sim.set_evaluator(spring)
    sim.run(argon_frame, 0)
    assert spring.last_energy == 0
    atoms = argon_frame["atoms"]
    atoms["x"][0] += 0.25
    argon_frame["atoms"] = atoms
    sim.run(argon_frame, 0)
    assert spring.last_energy == pytest.approx(0.0625)
    assert argon_frame["atoms"]["fx"][0] == pytest.approx(-0.5)
    sim.run(argon_frame.copy(), 0)
    assert spring.last_energy == 0


def test_run_keeps_temporary_across_crossing(argon_frame, n_atoms, device):
    atoms = argon_frame["atoms"]
    edge = argon_frame.box.lengths[0]
    atoms["x"][0] = edge - 0.01
    velocity = np.zeros(n_atoms)
    velocity[0] = 2
    atoms.insert("vx", velocity)
    argon_frame["atoms"] = atoms
    sim = MD(device=device, units="lj")
    sim.set_integrator(VelocityVerlet(0.01))
    sim.set_neighbor(NeighborList(2.5, 0.01))
    sim.set_evaluator(FixSpringSelf(1, device=device))
    gc.collect()
    sim.run(argon_frame, 0)
    sim.run(argon_frame, 1)
    assert argon_frame["atoms"]["ix"][0] == 1
    # F = -k (x - x0) with k = 1, from positions of up to one box edge.
    bound = tolerance(device, 2e-8, 2 * edge, "integration")
    assert argon_frame["atoms"]["fx"][0] == pytest.approx(-0.02, abs=bound)
