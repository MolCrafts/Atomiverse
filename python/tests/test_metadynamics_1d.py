"""Native CV ownership and hill history across public MD calls."""

import gc
from math import atan2, cos, exp, pi, sin, tan, tau

import atomiverse as atv
import numpy as np
import pytest
from _domains import needs
from _torsion import check_torsion, torsion_frame


@needs("ATV_BUILD_PATH")
def test_constructor():
    cv = atv.bias.DistanceCV(10, 11)
    with pytest.raises(ValueError, match="invalid parameters"):
        atv.bias.Metadynamics1D(cv, 0.1, 0.2, 300, pace=0)
    with pytest.raises(TypeError):
        atv.bias.Metadynamics1D((10, 11), 0.1, 0.2, 300)
    for coord in (cv, atv.bias.AngleCV(10, 11, 13), atv.bias.DihedralCV(10, 11, 13, 12)):
        bias = atv.bias.Metadynamics1D(coord, height=0.1, sigma=0.2, temperature=300)
        assert bias.device == "cpu"
        assert bias.n_hills() == bias.last_bias_energy() == bias.last_cv() == 0


@needs("ATV_BUILD_PATH", "ATV_BUILD_MINIMIZER")
def test_run_rejects_minimize_before_deposition(argon_frame):
    argon_frame["atoms"].insert("tag", np.arange(10, 18, dtype=np.int32))
    bias = atv.bias.Metadynamics1D(atv.bias.DistanceCV(10, 11), 0.1, 0.2, 300, pace=2)
    opt = atv.minimizer.Minimize(device="cpu", units="lj")
    opt.set_optimizer(atv.minimizer.SteepestDescent(0.01, device="cpu"))
    opt.set_evaluator(atv.bias.HarmonicBias(atv.bias.DistanceCV(10, 11), 1.0, 1.5))
    opt.set_evaluator(bias)
    opt.add_criterion(atv.minimizer.ForceConverged())
    with pytest.raises(ValueError, match="metadynamics_1d: use MD"):
        opt.run(argon_frame, 5)
    assert bias.n_hills() == 0
    assert bias.last_cv() == 0


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
def test_run_retains_temporary_bias(argon_frame):
    argon_frame["atoms"].insert("tag", np.arange(10, 18, dtype=np.int32))
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    md.set_evaluator(atv.bias.Metadynamics1D(atv.bias.DistanceCV(10, 11), 0.1, 0.2, 300))
    gc.collect()
    md.run(argon_frame, 10)
    assert argon_frame.meta["energy"] == 0
    md.run(argon_frame, 1)
    assert argon_frame.meta["energy"] == pytest.approx(0.1)


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
def test_run_continues_until_frame_changes(argon_frame):
    argon_frame["atoms"].insert("tag", np.arange(10, 18, dtype=np.int32))
    bias = atv.bias.Metadynamics1D(atv.bias.DistanceCV(10, 11), 0.1, 0.2, 300, pace=2)
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    md.set_evaluator(bias)
    md.run(argon_frame, 7)
    expected = bias.last_bias_energy()
    assert bias.n_hills() == 3
    assert bias.last_cv() == pytest.approx(3.4)
    fresh = argon_frame.copy()
    for steps, hills in [(2, 0), (1, 1), (1, 1), (3, 3)]:
        md.run(fresh, steps)
        assert bias.n_hills() == hills
        for _ in range(2):
            md.run(fresh, 0)
            assert bias.n_hills() == hills
    assert fresh.meta["energy"] == expected == bias.last_bias_energy()


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
@pytest.mark.parametrize("chunks", [(4,), (0, 1, 1, 0, 2)])
def test_run_counts_repeated_bias_launches(argon_frame, chunks):
    argon_frame["atoms"].insert("tag", np.arange(10, 18, dtype=np.int32))
    argon_frame["atoms"]["z"][1] = 1.0
    bias = atv.bias.Metadynamics1D(atv.bias.DistanceCV(10, 11), 0.125, 0.25, 1, bias_factor=1, pace=3)
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    md.set_evaluator(bias)
    md.set_evaluator(bias)

    def check(frame, hills, distance, last, total, radial):
        assert bias.n_hills() == hills
        forces = np.zeros((8, 3))
        forces[:2, 2] = [-radial, radial]
        actual = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
        for got, expected in (
            (bias.last_cv(), distance),
            (bias.last_bias_energy(), last),
            (frame.meta["energy"], total),
            (actual, forces),
        ):
            error = np.abs(np.asarray(got) - expected)
            assert np.all(error <= np.where(np.asarray(expected) == 0, 1e-10, 1e-8 * np.abs(expected)))

    # Deposits at launches 4, 7, ... contribute immediately. A continued
    # zero-step call leaves the last production pair of evaluations intact.
    launches = 0
    for steps in chunks:
        md.run(argon_frame, steps)
        launches += 2 * steps
        hills = max(0, (launches - 1) // 3)
        previous = max(0, (launches - 2) // 3)
        check(argon_frame, hills, 1.0, 0.125 * hills, 0.125 * (previous + hills), 0)

    # One sigma from the common center, both setup evaluations see all
    # hills. The Gaussian force on atom 11 is +V/sigma per evaluation.
    argon_frame["atoms"]["z"][1] = 1.25
    md.run(argon_frame, 0)
    energy = 2 * 0.125 * exp(-0.5)
    check(argon_frame, 2, 1.25, energy, 2 * energy, 2 * energy / 0.25)
    fresh = argon_frame.copy()
    md.run(fresh, 0)
    check(fresh, 0, 1.25, 0, 0, 0)


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
@pytest.mark.parametrize("sigma", [1e-160, np.nextafter(0.0, 1.0)])
def test_run_evaluates_narrow_hill_at_center_and_in_tail(argon_frame, sigma):
    argon_frame["atoms"].insert("tag", np.arange(10, 18, dtype=np.int32))
    bias = atv.bias.Metadynamics1D(atv.bias.DistanceCV(10, 11), 0.1, sigma, 300, pace=2)
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    md.set_evaluator(bias)
    md.run(argon_frame, 4)
    assert argon_frame.meta["energy"] == 0.1
    for axis in "xyz":
        np.testing.assert_array_equal(argon_frame["atoms"]["f" + axis], 0)

    argon_frame["atoms"]["x"][1] += 0.5
    md.run(argon_frame, 0)
    assert bias.n_hills() == 1
    assert argon_frame.meta["energy"] == 0
    for axis in "xyz":
        np.testing.assert_array_equal(argon_frame["atoms"]["f" + axis], 0)


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
@pytest.mark.parametrize("u", [-0.25, 0.25])
@pytest.mark.parametrize("t", [-0.25, -0.125, 0.0, 0.125, 0.25])
@pytest.mark.parametrize("width", [0.25, 1.25])
@pytest.mark.parametrize("gamma", [1, 10])
def test_run_signed_torsion_hills(u, t, width, gamma):
    cv = atv.bias.DihedralCV(1, 2, 3, 4)
    for options in ({}, {"periodic": False}, {"periodic": True}):
        periodic = options.get("periodic", False)
        for turn in (-1, 0, 1) if periodic else (0,):
            center = atan2(u, -1) + turn * tau
            frame = torsion_frame(-tan(center) if turn else u)
            bias = atv.bias.Metadynamics1D(cv, 0.1, width, 300, gamma, 1, **options)
            assert bias.periodic is periodic
            md = atv.md.MD(dt=0.0, units="metal")
            md.set_evaluator(bias)
            md.run(frame, 2)
            assert bias.n_hills() == 1
            check_torsion(frame, bias, u, 0.1, 0.0)

            frame["atoms"]["z"][3] = 5 + t
            md.run(frame, 0)
            assert bias.n_hills() == 1
            d = atan2(t, -1) - center
            if periodic:
                d = 0.0 if t == u else atan2(sin(d), cos(d))
            old = 0.1 * exp(-0.5 * (d / width) ** 2)
            scale = old * d / width**2
            check_torsion(frame, bias, t, old, scale)

            md.run(frame, 1)
            assert bias.n_hills() == 2
            kt = 300 * (1.380649e-23 / 1.602176634e-19)
            height = 0.1 if gamma == 1 else 0.1 * exp(-old / ((gamma - 1) * kt))
            check_torsion(frame, bias, t, old + height, scale)


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
@pytest.mark.parametrize("z", [-(2**-53), 0.0, 2**-53])
def test_periodic_hill_force_at_rounded_half_turn(z):
    frame = torsion_frame(0)
    frame["atoms"]["z"][:] = 0
    bias = atv.bias.Metadynamics1D(atv.bias.DihedralCV(1, 2, 3, 4), 1, 1, 300, 1, 1, periodic=True)
    md = atv.md.MD(dt=0.0, units="metal")
    md.set_evaluator(bias)
    md.run(frame, 2)
    assert bias.n_hills() == 1 and bias.last_cv() == pi
    frame["atoms"]["y"][3] = 6
    frame["atoms"]["z"][3] = z
    md.run(frame, 0)
    # Unit Gaussian centered on the negative y axis, with ds/dz_1 = -1.
    d = atan2(-z, -1) if z else pi
    assert bias.last_cv() == z
    assert frame["atoms"]["fz"][0] == pytest.approx(-d * exp(-0.5 * d**2), rel=1e-12)


@needs("ATV_BUILD_PATH")
def test_periodic_hill_arguments():
    cv = atv.bias.DihedralCV(1, 2, 3, 4)
    with pytest.raises(TypeError):
        atv.bias.Metadynamics1D(atv.bias.DistanceCV(1, 2), 0.1, 0.2, 300, periodic=True)
    with pytest.raises(TypeError):
        atv.bias.Metadynamics1D(cv, 0.1, 0.2, 300, 10, 1, True)
    bias = atv.bias.Metadynamics1D(cv, 0.1, 0.2, 300, periodic=True)
    with pytest.raises(AttributeError):
        bias.periodic = False
