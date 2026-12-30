"""Public spring/self registration and continued Frame semantics."""

import gc

import atomiverse as atv
import molpy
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


# LAMMPS 22 Jul 2025, periodic LJ box and atoms below, pair zero 2.5,
# nve dt 0.125, fix hold selected spring/self v_k axes (selected type 1),
# variable k equal ramp(start,stop), run start 0 stop 4, fix_modify hold
# energy yes, thermo_modify norm no. At steps 2 and 4, f_hold = pe,
# then gather_atoms x, v, f for tag 1. Tag 2 drifts freely in both cases.
_RAMP = {
    (0, "xyz", 2): (
        6.460361480712891,
        [2.35546875, 2.248046875, 7.62890625],
        [9.53369140625, 0.953369140625, -1.90673828125],
        [-4.9609375, -0.49609375, 0.9921875],
    ),
    (0, "xyz", 4): (
        44.74682582132118,
        [4.491060256958008, 2.461606025695801, 7.201787948608398],
        [6.7070841789245605, 0.670708417892456, -1.341416835784912],
        [-18.46424102783203, -1.8464241027832031, 3.6928482055664062],
    ),
    (4, "xz", 2): (
        6.198883056640625,
        [2.31640625, 2.25, 7.63671875],
        [9.22607421875, 1.0, -1.84521484375],
        [-4.8828125, 0.0, 0.9765625],
    ),
    (4, "xz", 4): (
        0.0,
        [4.491060256958008, 2.5, 7.201787948608398],
        [8.476333618164062, 1.0, -1.6952667236328125],
        [0.0, 0.0, 0.0],
    ),
}


@pytest.mark.parametrize("start,stop,axes", [(0, 4, "xyz"), (4, 0, "xz")])
@pytest.mark.parametrize("chunks", [(4,), (0, 1, 1, 0, 2)])
def test_ramp_by_tag(start, stop, axes, chunks):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(8.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("type_id", np.array([1, 2], dtype=np.uint64))
    atoms.insert("mass", np.ones(2))
    free = np.array([-0.5, 0.25, 0.5])
    positions = np.array([[7.875, 2, 0.125], [3, 5, 4]])
    velocities = np.array([[10, 1, -2], free])
    for d, axis in enumerate("xyz"):
        atoms.insert(axis, positions[:, d].copy())
        atoms.insert("v" + axis, velocities[:, d].copy())
        atoms.insert("i" + axis, np.array([d - 1, 0], dtype=np.int32))
    frame["atoms"] = atoms
    sim = atv.md.MD(units="lj")
    sim.set_integrator(VelocityVerlet(0.125))
    sim.set_neighbor(NeighborList(2.5, 0.3))
    spring = atv.md.FixSpringSelf(start, axes, type_id=1, ramp=(stop, 0, 4))
    sim.set_evaluator(spring)
    step = 0
    for n in chunks:
        sim.run(frame, n)
        step += n
        if step == 0:
            assert spring.last_energy == 0
        if step < 2:
            continue
        energy, x, v, force = _RAMP[start, axes, step]
        for actual in (spring.last_energy, frame.meta["energy"]):
            assert actual == pytest.approx(energy, rel=1e-8, abs=1e-10)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(np.asarray(atoms["tag"])[order], [1, 2])
        for prefix, expected in (
            ("", [x, [3, 5, 4] + step * 0.125 * free]),
            ("v", [v, free]),
            ("f", [force, [0, 0, 0]]),
            ("i", np.zeros((2, 3))),
        ):
            actual = np.column_stack([atoms[prefix + a] for a in "xyz"])[order]
            if prefix == "i":
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


def test_ramp_is_read_only():
    assert atv.md.FixSpringSelf(4).ramp is None
    first = 2**53 + 1
    schedule = (0.5, first, first + 4)
    spring = atv.md.FixSpringSelf(4, ramp=schedule)
    assert spring.ramp == schedule
    with pytest.raises(AttributeError):
        spring.ramp = None


def test_ramp_rejects_unsupported_device_and_fractional_step():
    with pytest.raises(ValueError, match="ramps require"):
        atv.md.FixSpringSelf(2, ramp=(0, 0, 2), device="cuda")
    with pytest.raises(TypeError):
        atv.md.FixSpringSelf(2, ramp=(0, 0.5, 2))
    with pytest.raises(ValueError, match="first < last"):
        atv.md.FixSpringSelf(2, ramp=(0, 2, 2))


def test_ramp_refresh_and_new_frame(argon_frame):
    sim = atv.md.MD(units="lj")
    sim.set_integrator(VelocityVerlet(0.001))
    spring = atv.md.FixSpringSelf(4.0, "x", ramp=(0.0, 0, 4))
    sim.set_evaluator(spring)
    atoms = argon_frame["atoms"]
    for axis in "xyz":
        atoms.insert("v" + axis, np.zeros(len(atoms["x"])))
    argon_frame["atoms"] = atoms
    sim.run(argon_frame, 2)
    atoms = argon_frame["atoms"]
    atoms["x"][0] += 0.25
    argon_frame["atoms"] = atoms
    sim.run(argon_frame, 0)
    assert spring.last_energy == pytest.approx(0.0625)
    assert argon_frame["atoms"]["fx"][0] == pytest.approx(-0.5)
    fresh = argon_frame.copy()
    sim.run(fresh, 0)
    assert spring.last_energy == 0
    atoms = fresh["atoms"]
    atoms["x"][0] += 0.25
    fresh["atoms"] = atoms
    sim.run(fresh, 0)
    assert spring.last_energy == pytest.approx(0.125)
    assert fresh["atoms"]["fx"][0] == pytest.approx(-1.0)
