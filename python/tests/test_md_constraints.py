"""Distance constraints, including local SETTLE water registration."""

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from atomiverse._binding import _cpp
from atomiverse.md import MD, FixLincs, FixRattle, FixSettle, FixShake
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut


@pytest.mark.parametrize("constraint", [FixShake, FixRattle, FixLincs])
def test_constraint_rejects_invalid_parameters(constraint):
    for dt in [0, -1, float("inf"), float("nan")]:
        with pytest.raises(ValueError, match="positive finite dt"):
            constraint(dt)
    rule = constraint(0.5)
    with pytest.raises(ValueError, match="nonnegative type"):
        rule.constrain_bond(-1, 1.09)
    with pytest.raises(ValueError, match="positive finite distance"):
        rule.constrain_angle(0, float("nan"))
    rule.constrain_bond(1, 1.09)
    with pytest.raises(ValueError, match="duplicate type rule"):
        rule.constrain_bond(1, 1.1)


@pytest.mark.parametrize("constraint", [FixShake, FixRattle])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_constraint_registers_on_native_driver(constraint, device):
    if device == "cuda" and not hasattr(_cpp, "_CudaMD"):
        pytest.skip("CUDA driver not built")
    fix = constraint(0.5, tolerance=1e-4, max_iter=900)
    fix.constrain_bond(0, 1.09)
    fix.constrain_angle(1, 1.72)
    sim = MD(device=device)
    sim.set_integrator(VelocityVerlet(0.5))
    sim.set_evaluator(LJCut(1.0, 1.0, 2.0))
    sim.set_neighbor(NeighborList(2.0, 0.5))
    sim.set_observer(fix)
    sim.build()


def test_lincs_registers_on_cpu_and_is_refused_on_cuda():
    with pytest.raises(ValueError, match="expansion order"):
        FixLincs(0.5, order=0)
    fix = FixLincs(0.5, tolerance=1e-4, max_iter=900, order=6)
    fix.constrain_bond(0, 1.09)
    sim = MD(device="cpu")
    sim.set_integrator(VelocityVerlet(0.5))
    sim.set_evaluator(LJCut(1.0, 1.0, 2.0))
    sim.set_neighbor(NeighborList(2.0, 0.5))
    sim.set_observer(fix)
    sim.build()
    if hasattr(_cpp, "_CudaMD"):
        with pytest.raises(ValueError, match="cpu"):
            MD(device="cuda").set_observer(fix)


def test_settle_registration_validates_geometry_and_tags():
    for bad in (0, -1, float("inf"), float("nan")):
        for args in ((bad,), (1, bad), (1, 1, bad)):
            with pytest.raises(ValueError, match="finite and positive"):
                FixSettle(*args)
    with pytest.raises(ValueError, match="triangle inequality"):
        FixSettle(1, 1, 2)
    fix = FixSettle(1)
    with pytest.raises(ValueError, match="distinct"):
        fix.add_water(12, 13, 12)


def test_settle_device_guard_rejects_cuda(monkeypatch):
    # Exercise the Python guard before native dispatch, even in a CPU build.
    sim = MD(device="cpu")
    monkeypatch.setattr(sim, "_device", "cuda")
    with pytest.raises(ValueError, match=r"FixSettle.*CPU"):
        sim.set_observer(FixSettle(1))


@pytest.mark.parametrize("moving", [None, 42, 25])
def test_settle_run_owns_tag_snapshot(moving):
    import molpy
    import numpy as np

    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.cube(24.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([42, 17, 25], dtype=np.int32))
    atoms.insert("type_id", np.array([2, 1, 2], dtype=np.uint64))
    atoms.insert("mass", np.array([1.008, 15.9994, 1.008]))
    half = 1.5139 / 2
    atoms.insert("x", np.array([5 - half, 5, 5 + half]))
    atoms.insert("y", np.array([5, 5 + np.sqrt(0.9572**2 - half**2), 5]))
    atoms.insert("z", np.full(3, 5.0))
    for axis in "xyz":
        velocity = np.full(3, 0.002)
        if axis == "z" and moving is not None:
            velocity[np.asarray(atoms["tag"]) == moving] += 1e-11
        atoms.insert("v" + axis, velocity)
    frame["atoms"] = atoms
    sim = MD(device="cpu", units="real")
    sim.set_integrator(VelocityVerlet(1))
    sim.set_evaluator(LJCut(0.0, 1.0, 8.5))
    sim.set_neighbor(NeighborList(8.5, 2.0))
    fix = FixSettle(dt=1)
    fix.add_water(tag_O=17, tag_H1=42, tag_H2=25)
    sim.set_observer(fix)
    fix.add_water(4, 5, 6)
    del fix
    sim.run(frame, 1)
    if moving is None:
        np.testing.assert_allclose(frame["atoms"]["z"], 5.002, atol=1e-12, rtol=0)
    else:
        atoms = frame["atoms"]
        active = np.asarray(atoms["tag"]) == moving
        for key in ("vx", "vy", "vz"):
            a, b = np.asarray(atoms[key])[~active]
            assert a == b
        vz = np.asarray(atoms["vz"])
        assert vz[active][0] - vz[~active][0] == pytest.approx(1e-11, abs=5e-19)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaMD") else ["cpu"])
def test_rattle_projects_before_forces_and_continues(bonded_frame, device):
    import numpy as np

    atoms = bonded_frame["atoms"]
    atoms.insert("type_id", np.ones(4, dtype=np.uint32))
    atoms.insert("vx", np.array([0.0, 0.2, 0.0, 0.0]))
    for key in ("vy", "vz"):
        atoms.insert(key, np.zeros(4))
    md = MD(device=device, units="lj")
    md.set_integrator(VelocityVerlet(0.001))
    md.set_neighbor(NeighborList(2.5, 0.3))
    md.set_evaluator(LJCut(1.0, 1.0, 2.5, s12=0.0))
    single = device == "cuda" and _cpp._CudaMD._integration_epsilon == np.finfo(np.float32).eps
    if single:
        with pytest.raises(ValueError, match="integration precision floor"):
            md.set_observer(FixRattle(0.001, tolerance=1e-12))
        fix = FixRattle(0.001)
        tolerance = 64 * _cpp._CudaMD._integration_epsilon
    else:
        tolerance = 1e-12
        fix = FixRattle(0.001, tolerance=tolerance)
    fix.constrain_bond(0, 0.98)
    md.set_observer(fix)
    for steps in (0, 2, 3):
        md.run(bonded_frame, steps)
        atoms = bonded_frame["atoms"]
        order = np.argsort(atoms["tag"])
        x, v = (np.column_stack([atoms[p + d] for d in "xyz"])[order] for p in ("", "v"))
        r = x[1] - x[0]
        r -= 20 * np.rint(r / 20)
        assert abs(r @ r - 0.98**2) <= tolerance * 0.98**2
        assert abs(r @ (v[1] - v[0])) <= tolerance * 0.98**2
        if steps == 0:
            np.testing.assert_allclose(v[:2, 0], 0.1, atol=np.spacing(np.float32(0.1)) if single else 1e-13, rtol=0)
            # Only atoms 2 and 3 act on row 1, both at dx = -0.01.
            dx, force_rtol = -0.01, 1e-10
            if device == "cuda" and _cpp._CudaMD._force_epsilon == np.finfo(np.float32).eps:
                # Force kernels see only the primary FP32 coordinate, even in
                # mixed mode. Allow for rounding in the LJ powers and sum.
                dx = float(np.float32(x[1, 0])) - 1.0
                force_rtol = 32 * _cpp._CudaMD._force_epsilon
            expected = sum(24 * dx * (2 / q**7 - 1 / q**4) for q in (1 + dx**2, 2 + dx**2))
            assert np.asarray(atoms["fx"])[order[1]] == pytest.approx(expected, rel=force_rtol)
