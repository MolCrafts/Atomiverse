"""Borrowed cosine field on a continuing molpy Frame."""

import gc
import math

import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse import NeighborList
from atomiverse.md import MD, FixOscillatingEfield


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
    assert field.dt == 0.001
    with pytest.raises(ValueError, match="positive"):
        field.set_timestep(0)
    field.set_timestep(0.003)
    field.Ex0, field.Ey0, field.Ez0 = 0.03, 0.04, 0.05
    field.period, field.phase = 0.013, -0.21
    for step in (4, 5):
        before = np.asarray(argon_frame["atoms"]["vx"]).copy()
        sim.run(argon_frame, 1)
        assert field.dt == 0.001
        waves = [math.cos(2 * math.pi * n * 0.001 / 0.013 - 0.21) for n in (step - 1, step)]
        atoms = argon_frame["atoms"]
        for key, amplitude in zip(("fx", "fy", "fz"), (0.03, 0.04, 0.05)):
            np.testing.assert_allclose(atoms[key], amplitude * waves[1], rtol=0, atol=1e-12)
        # eV/angstrom per atomic mass unit to angstrom/ps²
        ftm2v = 1.602176634e-19 * 6.02214076e23 / 10
        impulse = 0.0005 * 0.03 * sum(waves) * ftm2v / 39.948
        np.testing.assert_allclose(np.asarray(atoms["vx"]) - before, impulse, rtol=0, atol=1e-12)
