"""Public Brownian integrator and MD slot ownership."""

import gc

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as atv
from atomiverse.md.integrator import Brownian


def test_constructor():
    assert atv.md.integrator.Brownian is Brownian
    move = Brownian(dt=0.01, D=0.125)
    assert (move.dt, move.D) == (0.01, 0.125)
    with pytest.raises(AttributeError):
        move.D = 1
    for args in [(0, 1), (1, -1), (1, 1, np.nan)]:
        with pytest.raises(ValueError, match=r"(dt|D|temperature) must be > 0"):
            Brownian(*args)


def test_reject_wrong_device(monkeypatch):
    sim = atv.md.MD(device="cpu", units="lj")
    monkeypatch.setattr(sim, "_device", "cuda")
    with pytest.raises(ValueError, match="requires MD"):
        sim.set_integrator(Brownian(0.01, 0.125))


@pytest.mark.parametrize("first", [True, False])
def test_reject_extra_thermostat(first):
    sim = atv.md.MD(device="cpu", units="lj")
    move = Brownian(0.01, 0.125)
    bath = atv.md.thermostat.Langevin(1.25, 1.25, 1, 0.01, 7)
    if first:
        sim.set_integrator(move)
        with pytest.raises(ValueError, match="thermostat"):
            sim.set_thermostat(bath)
    else:
        sim.set_thermostat(bath)
        with pytest.raises(ValueError, match="thermostat"):
            sim.set_integrator(move)


def test_run_keeps_temporary_alive_and_uses_initial_force(argon_frame, n_atoms):
    atoms = argon_frame["atoms"]
    atoms.insert("charge", np.ones(n_atoms))
    atoms.insert("tag", np.arange(1, n_atoms + 1, dtype=np.int32))
    for key in "xyz":
        atoms[key][:] += 1
        atoms.insert("v" + key, np.ones(n_atoms))
    positions = []
    for field in (0.0, 0.5):
        frame = argon_frame.copy()
        sim = atv.md.MD(device="cpu", units="lj")
        sim.set_integrator(Brownian(0.01, 0.125, temperature=1.25, seed=271828))
        sim.set_evaluator(atv.md.FixEfield(field, 0.0, 0.0))
        gc.collect()
        sim.run(frame, 1)
        result = frame["atoms"]
        positions.append(result["x"][np.argsort(result["tag"])])
        np.testing.assert_array_equal(result["vx"], np.ones(n_atoms))
        with pytest.raises(RuntimeError):
            sim.set_integrator(Brownian(0.01, 0.125))
    np.testing.assert_allclose(positions[1] - positions[0], 0.0005, rtol=1e-8)


def test_run_takes_all_bits_of_the_seed(argon_frame, n_atoms):
    argon_frame["atoms"].insert("charge", np.ones(n_atoms))
    argon_frame["atoms"].insert("tag", np.arange(1, n_atoms + 1, dtype=np.int32))
    positions = []
    for seed in (271828, 2**48 + 271828):
        frame = argon_frame.copy()
        sim = atv.md.MD(device="cpu", units="lj")
        sim.set_integrator(Brownian(0.01, 0.125, 1.25, seed))
        sim.set_evaluator(atv.md.FixEfield(0.0, 0.0, 0.0))
        sim.run(frame, 1)
        positions.append(np.asarray(frame["atoms"]["x"]).copy())
    assert not np.array_equal(*positions)
