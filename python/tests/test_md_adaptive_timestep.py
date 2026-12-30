"""Verlet interval selection through the public MD handle."""

import gc
import math

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from molpy.io.mrec import MrecReader

skip_module_unless("ATV_BUILD_MD")


def _pair():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    for key, values in {
        "x": [4.0, 5.08],
        "y": [4.0, 4.38],
        "z": [4.0, 4.26],
        "vx": [0.41, -0.17],
        "vy": [0.09, 0.12],
        "vz": [0.03, -0.06],
        "mass": [1.0, 2.5],
    }.items():
        atoms.insert(key, np.array(values))
    atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    frame["atoms"] = atoms
    return frame


def _driver(**options):
    sim = atv.md.MD(dt=0.005, units="lj")
    sim.enable_profiling("off")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5, energy_shift=False))
    return sim.set_adaptive_timestep(0.015, **options)


def test_adaptive_timestep_readback():
    sim = atv.md.MD(dt=0.005, units="lj")
    assert sim.adaptive_timestep is None
    sim.set_adaptive_timestep(0.015)
    limits = sim.adaptive_timestep
    assert limits.xmax == 0.015
    assert limits.every == 1
    assert limits.tmin is limits.tmax is limits.emax is limits.group_mask is None
    with pytest.raises(AttributeError):
        limits.xmax = 1.0
    with pytest.raises(AttributeError):
        sim.adaptive_timestep = None
    configured = _driver(every=3, tmin=0.0, tmax=0.04, emax=0.003, group_mask=2).adaptive_timestep
    assert configured.every == 3
    assert configured.tmin == 0.0
    assert configured.tmax == 0.04
    assert configured.emax == 0.003
    assert configured.group_mask == 2


# LAMMPS 22 Jul 2025 Update 4 (wheel 2025.7.22.4.0). Input as above,
# units lj, periodic, unshifted lj/cut, fix nve and fix dt/reset
# 3 NULL 0.04 0.015 emax 0.003 units box. Thermo norm no: time, dt, pe, ke,
# followed by gather_atoms x,v,f in tag order. Each run has normal setup.
def test_verlet_clock_and_state():
    x = [
        4.0048879666189166,
        4.001087961844023,
        4.0003765533366815,
        5.077974930917031,
        4.381381758582869,
        4.259290319182103,
    ]
    v = [
        0.4290449647920366,
        0.096724768375807,
        0.034589937128990444,
        -0.17761798591681463,
        0.11731009264967722,
        -0.06183597485159617,
    ]
    f = [1.5696623502853282, 0.5562763081168073, 0.37872717099305425]
    frame = _pair()
    sim = _driver(every=3, tmax=0.04, emax=0.003)
    for steps in (0, 1, 2):
        sim.run(frame, steps)
    assert sim.time == pytest.approx(0.011647072567166097, rel=1e-8)
    assert sim.timestep == pytest.approx(0.0039816882541976175, rel=1e-8)
    assert frame.meta["energy"] == pytest.approx(-0.9557071182325231, rel=1e-8)
    assert frame.meta["kinetic"] == pytest.approx(0.15873273137125654, rel=1e-8)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    for prefix, expected in (("", x), ("v", v), ("f", f + [-a for a in f])):
        actual = np.column_stack([atoms[prefix + k] for k in "xyz"])[order]
        np.testing.assert_allclose(actual.ravel(), expected, rtol=1e-8, atol=0)


# Same reference and input, every 1 and emax 0.002. Thermo dt at setup,
# then time and dt after six steps.
def test_a_fresh_frame_restarts_the_clock():
    sim = _driver(emax=0.002)
    sim.run(_pair(), 6)
    assert sim.time == pytest.approx(0.015696881615890345, rel=1e-8)
    assert sim.timestep == pytest.approx(0.0027009041448271863, rel=1e-8)
    sim.run(_pair(), 0)
    assert sim.time == 0
    assert sim.timestep == pytest.approx(0.0025763158604598137, rel=1e-8)


def test_field_phase_and_recorded_times(tmp_path):
    frame = _pair()
    frame["atoms"].insert("charge", np.ones(2))
    sim = _driver(emax=0.002)
    wave = atv.md.FixOscillatingEfield(0.1, 0, 0, period=0.04, dt=0.005)
    sim.set_evaluator(wave)
    path = tmp_path / "adaptive.mrec"
    sim.set_record(atv.recorder.MrecRecorder(str(path), 1))
    sim.run(frame, 0)
    times = [0.0]
    for _ in range(4):
        times.append(times[-1] + sim.timestep)
        sim.run(frame, 1)
        assert sim.time == pytest.approx(times[-1], abs=1e-14)
        assert wave.timestep == sim.timestep
        # Pair forces cancel, so the sum measures just the external field.
        assert sum(frame["atoms"]["fx"]) == pytest.approx(0.2 * math.cos(2 * math.pi * times[-1] / 0.04), abs=1e-12)
    del sim
    gc.collect()
    with MrecReader(path) as reader:
        np.testing.assert_allclose(reader.time, times, atol=1e-14, rtol=0)


def test_mask_and_unsupported_clocks():
    frame = _pair()
    with pytest.raises(ValueError, match="group_mask"):
        _driver(group_mask=2).run(frame, 0)
    frame["atoms"].insert("group_mask", np.array([1, 2], dtype=np.uint64))
    sim = _driver(group_mask=2)
    sim.run(frame, 0)
    assert sim.timestep > 0.04
    with pytest.raises(RuntimeError, match="already run"):
        sim.set_adaptive_timestep(0.1)
    with pytest.raises((ValueError, RuntimeError), match=r"rRESPA|respa"):
        _driver().set_respa([2]).run(_pair(), 1)
