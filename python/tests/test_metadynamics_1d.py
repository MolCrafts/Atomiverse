"""Native CV ownership and hill history across public MD calls."""

import gc

import numpy as np
import pytest

import atomiverse as atv
from _domains import needs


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
