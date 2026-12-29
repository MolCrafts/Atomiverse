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
@pytest.mark.parametrize(
    "schedule,elapsed,dt,pe,ke,x,v,f",
    [
        (
            [6],
            0.023536054318677842,
            0.004242507183260845,
            -0.9670212738200468,
            0.17004365218891243,
            [
                4.010096653211866,
                4.002276198780511,
                4.000813814652238,
                5.075820122389342,
                4.38276114496151,
                4.258544743531808,
            ],
            [
                0.4467917014557091,
                0.10303684263752592,
                0.03887668602259164,
                -0.1847166805822836,
                0.11478526294498964,
                -0.06355067440903665,
            ],
            [1.4110851439799454, 0.5037860857830145, 0.34125201837471136],
        ),
        (
            [],
            0,
            0.0038644737906897205,
            -0.9441468613105592,
            0.147175,
            [4, 4, 4, 5.08, 4.38, 4.26],
            [0.41, 0.09, 0.03, -0.17, 0.12, -0.06],
            [1.6969057886734964, 0.5970594441628966, 0.408514356532508],
        ),
        (
            [1],
            0.0038644737906897205,
            0.0038644737906897205,
            -0.9480136433354888,
            0.15104100489699807,
            [
                4.00159710518349,
                4.000352260931104,
                4.000118984622628,
                5.07933797108386,
                4.380461953538906,
                4.259766911408995,
            ],
            [
                0.41648147670801955,
                0.09228320764382351,
                0.03156092544084557,
                -0.1725925906832078,
                0.1190867169424706,
                -0.060624370176338226,
            ],
            [1.6574845159701501, 0.5845801618938027, 0.3993190124535357],
        ),
        (
            [1, 2],
            0.011647072567166097,
            0.0039816882541976175,
            -0.9557071182325231,
            0.15873273137125654,
            [
                4.0048879666189166,
                4.001087961844023,
                4.0003765533366815,
                5.077974930917031,
                4.381381758582869,
                4.259290319182103,
            ],
            [
                0.4290449647920366,
                0.096724768375807,
                0.034589937128990444,
                -0.17761798591681463,
                0.11731009264967722,
                -0.06183597485159617,
            ],
            [1.5696623502853282, 0.5562763081168073, 0.37872717099305425],
        ),
        (
            [1, 2, 3],
            0.02359213732975895,
            0.004244189031613313,
            -0.9670728798387195,
            0.1700952168814066,
            [
                4.010121717728923,
                4.002281979767466,
                4.000815996654916,
                5.075809760084452,
                4.382767581516456,
                4.258541178746205,
            ],
            [
                0.4468707701903114,
                0.10306507128747135,
                0.038895807630544024,
                -0.18474830807612452,
                0.11477397148501146,
                -0.0635583230522176,
            ],
            [1.4102603073614164, 0.5035092075192033, 0.34105627544386224],
        ),
    ],
)
def test_verlet_clock_and_state(schedule, elapsed, dt, pe, ke, x, v, f):
    frame = _pair()
    sim = _driver(every=3, tmax=0.04, emax=0.003)
    sim.run(frame, 0)
    for steps in schedule:
        sim.run(frame, steps)
    assert sim.time == pytest.approx(elapsed, rel=1e-8, abs=1e-10)
    assert sim.timestep == pytest.approx(dt, rel=1e-8)
    assert frame.meta["energy"] == pytest.approx(pe, rel=1e-8)
    assert frame.meta["kinetic"] == pytest.approx(ke, rel=1e-8)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    for prefix, expected in (("", x), ("v", v), ("f", f + [-a for a in f])):
        actual = np.column_stack([atoms[prefix + k] for k in "xyz"])[order]
        np.testing.assert_allclose(actual.ravel(), expected, rtol=1e-8, atol=0)


# Same reference and input, every 1 and the bounds shown. Thermo dt at setup,
# then time and dt after six steps.
@pytest.mark.parametrize(
    "options,initial,elapsed,final",
    [
        ({}, 0.03310271594221347, 0.19338664346718834, 0.07095311152757698),
        ({"emax": 0.002}, 0.0025763158604598137, 0.015696881615890345, 0.0027009041448271863),
        ({"tmin": 0.05, "tmax": 0.08}, 0.05, 0.31916830228994647, 0.05),
        ({"tmax": 0.004}, 0.004, 0.024, 0.004),
    ],
)
def test_bounds_and_fresh_frame(options, initial, elapsed, final):
    sim = _driver(**options)
    frame = _pair()
    sim.run(frame, 6)
    assert sim.time == pytest.approx(elapsed, rel=1e-8)
    assert sim.timestep == pytest.approx(final, rel=1e-8)
    sim.run(_pair(), 0)
    assert sim.time == 0
    assert sim.timestep == pytest.approx(initial, rel=1e-8)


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
