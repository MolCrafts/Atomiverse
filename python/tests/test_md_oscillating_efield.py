"""Borrowed cosine field on a continuing molpy Frame."""

import gc
import math

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse.md import MD, FixOscillatingEfield
from atomiverse.neighbor import NeighborList


def test_requires_charge_and_keeps_field_alive(argon_frame, n_atoms):
    argon_frame.meta["units_style"] = "metal"
    sim = MD(dt=0.001, units="metal")
    sim.set_neighbor(NeighborList(2.0, 0.5))
    sim.set_evaluator(FixOscillatingEfield(0.1, 0, 0, 0.008, 0.001))
    gc.collect()
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(argon_frame, 0)
    argon_frame["atoms"].insert("charge", np.ones(n_atoms))
    sim.run(argon_frame, 0)
    np.testing.assert_allclose(argon_frame["atoms"]["fx"], 0.1, atol=1e-12, rtol=0)


def test_live_schedule_and_integrator_clock(argon_frame, n_atoms):
    argon_frame.meta["units_style"] = "metal"
    argon_frame["atoms"].insert("charge", np.ones(n_atoms))
    field = FixOscillatingEfield(0.1, 0, 0, period=0.008, dt=0.002)
    sim = MD(dt=0.001, units="metal")
    sim.set_neighbor(NeighborList(2.0, 0.5))
    sim.set_evaluator(field)
    sim.run(argon_frame, 3)
    assert field.timestep == 0.001
    with pytest.raises(ValueError, match="positive"):
        field.set_timestep(0)
    field.set_timestep(0.003)
    field.set_field(Ex0=0.03, Ey0=0.04, Ez0=0.05)
    field.set_waveform(period=0.013, phase=-0.21)
    for step in (4, 5):
        before = np.asarray(argon_frame["atoms"]["vx"]).copy()
        sim.run(argon_frame, 1)
        assert field.timestep == 0.001
        waves = [math.cos(2 * math.pi * n * 0.001 / 0.013 - 0.21) for n in (step - 1, step)]
        atoms = argon_frame["atoms"]
        for key, amplitude in zip(("fx", "fy", "fz"), (0.03, 0.04, 0.05), strict=True):
            np.testing.assert_allclose(atoms[key], amplitude * waves[1], rtol=0, atol=1e-12)
        # eV/angstrom per atomic mass unit to angstrom/ps²
        ftm2v = 1.602176634e-19 * 6.02214076e23 / 10
        impulse = 0.0005 * 0.03 * sum(waves) * ftm2v / 39.948
        np.testing.assert_allclose(np.asarray(atoms["vx"]) - before, impulse, rtol=0, atol=1e-12)


def test_shared_field_uses_active_driver_units(argon_frame, n_atoms):
    argon_frame["atoms"].insert("charge", np.ones(n_atoms))
    argon_frame.meta["units_style"] = "metal"
    real_frame = argon_frame.copy()
    real_frame.meta["units_style"] = "real"
    field = FixOscillatingEfield(1, 0, 0, period=1, dt=0.001)
    metal = MD(dt=0.001, units="metal")
    real = MD(dt=0.001, units="real")
    for sim, frame in ((metal, argon_frame), (real, real_frame)):
        sim.set_neighbor(NeighborList(2.0, 0.5))
        sim.set_evaluator(field)
        sim.run(frame, 0)

    # A unit charge in 1 V/angstrom sees 1 eV/angstrom, converted to kcal/mol/angstrom.
    kcal_per_mol = 1.602176634e-19 * 6.02214076e23 / 4184
    np.testing.assert_allclose(real_frame["atoms"]["fx"], kcal_per_mol, rtol=0, atol=1e-12)
    field.set_field(2, 0, 0)
    metal.run(argon_frame, 0)
    np.testing.assert_allclose(argon_frame["atoms"]["fx"], 2, rtol=0, atol=1e-12)
