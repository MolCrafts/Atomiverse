"""Public Brownian integrator and MD slot ownership."""

import gc

import molpy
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


def test_run_full_seed_and_paired_drift(argon_frame, n_atoms):
    # LAMMPS 22 Jul 2025 Update 4, two ranks, units lj, q=1, fix efield 0.5 -0.25 0,
    # fix brownian 1.25 271828 gamma_t 10 rng none, dt=0.01, run 1. Subtract
    # same-seed displacements to isolate the drift of each Gaussian step.
    atoms = argon_frame["atoms"]
    atoms.insert("charge", np.ones(n_atoms))
    atoms.insert("tag", np.arange(n_atoms, 0, -1, dtype=np.int32))
    for axis in "xyz":
        atoms[axis][:] += 1
        atoms.insert("v" + axis, np.arange(n_atoms, dtype=float) + 1)
    seed = 2**48 + 271828
    positions = []
    for key, field in [(271828, 0.0), (seed, 0.0), (seed, 0.5)]:
        frame = argon_frame.copy()
        sim = atv.md.MD(device="cpu", units="lj")
        sim.set_integrator(Brownian(0.01, 0.125, 1.25, key))
        sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.1))
        sim.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
        sim.set_evaluator(atv.md.FixEfield(field, -field / 2, 0.0))
        sim.run(frame, 1)
        result = frame["atoms"]
        np.testing.assert_array_equal(result["tag"], atoms["tag"])
        for axis in "xyz":
            np.testing.assert_array_equal(result["v" + axis], atoms["v" + axis])
        positions.append(np.column_stack([result[axis] for axis in "xyz"]))
    assert not np.array_equal(positions[0], positions[1])
    drift = positions[2] - positions[1]
    np.testing.assert_allclose(drift[:, 0], 0.0004999999999995425, rtol=1e-8)
    np.testing.assert_allclose(drift[:, 1], -0.000250000000000479, rtol=1e-8)
    np.testing.assert_allclose(drift[:, 2], 0, atol=1e-10)


def test_run_initial_shifted_pair():
    # LAMMPS 22 Jul 2025 Update 4, processors 2 1 1, units lj, same box and pair,
    # pair_style lj/cut 2.5, pair_modify shift yes, thermo_modify norm no, run 0.
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(16)
    atoms = molpy.Block()
    atoms.insert("x", np.array([7.5, 8.7]))
    for axis in "yz":
        atoms.insert(axis, np.full(2, 8.0))
    for axis in "xyz":
        atoms.insert("v" + axis, np.ones(2))
    atoms.insert("tag", np.array([12, 7], dtype=np.int32))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.ones(2, dtype=np.uint32))
    frame["atoms"] = atoms
    sim = atv.md.MD(device="cpu", units="lj")
    sim.set_integrator(Brownian(0.01, 0.125, 1.25, 271828))
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    sim.run(frame, 0)
    np.testing.assert_allclose(frame.meta["energy"], -0.8746483964470774, rtol=1e-8)
    np.testing.assert_allclose(frame["atoms"]["fx"], [2.211693342223072, -2.211693342223072], rtol=1e-8)
    for axis in "yz":
        np.testing.assert_allclose(frame["atoms"]["f" + axis], 0, atol=1e-10)
