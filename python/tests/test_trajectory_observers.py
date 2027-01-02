"""Public streaming observers borrow one MD trajectory and retain their results."""

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_ANALYSIS")


@pytest.fixture
def tagged_frame(argon_frame, n_atoms):
    argon_frame["atoms"].insert("tag", np.arange(1, n_atoms + 1, dtype=np.int32))
    return argon_frame


def test_continued_capture_and_result_lifetime(tagged_frame):
    rdf = atv.md.RDF(r_max=3, n_bins=6, freq=3)
    msd = atv.md.MSD(dt=0.02, freq=2, window=4)
    vacf = atv.md.VACF(dt=0.01, resolution=2)
    sim = atv.md.MD(dt=0.01, units="lj")
    sim.set_thermostat(atv.md.thermostat.Langevin(1, 1, 1, 0.01, 7))
    for obs in (rdf, msd, vacf):
        assert sim.set_observer(obs) is sim
        with pytest.raises(TypeError):
            atv.md.MD().set_evaluator(obs)
    assert (rdf.freq, msd.freq, vacf.freq) == (3, 2, 0)
    sim.run(tagged_frame, 0)
    assert (rdf.n_samples, msd.n_frames, vacf.n_frames) == (1, 1, 1)
    sim.run(tagged_frame, 6)
    sim.run(tagged_frame, 3)
    assert (rdf.n_samples, msd.n_frames, vacf.n_frames) == (4, 5, 10)
    assert sim.capture_stats()["captures"] == 10
    for obs, field in [(rdf, "gr"), (msd, "diffusion"), (vacf, "curve")]:
        with pytest.raises(RuntimeError, match="no result"):
            getattr(obs, field)
    sim.shutdown()
    assert len(rdf.bin_centers) == len(rdf.gr) == 6
    assert len(msd.curve) == len(msd.lag_times) == 5
    assert len(vacf.curve) == len(vacf.lag_times) == 3
    assert np.isfinite(msd.diffusion)
    with pytest.raises(RuntimeError, match="shut down"):
        sim.run(tagged_frame, 1)
    del sim
    assert msd.lag_times[-1] == 0.08
    assert vacf.lag_times[-1] == 0.02
    with pytest.raises(ValueError, match="new RDF"):
        atv.md.MD().set_observer(rdf)


def test_finalization_reports_short_record(tagged_frame):
    msd = atv.md.MSD(0.01, window=4)
    vacf = atv.md.VACF(0.01, resolution=4)
    sim = atv.md.MD(dt=0.01, units="lj")
    sim.set_evaluator(atv.md.FixAddForce(0, 0, 0, 1))
    sim.set_observer(msd).set_observer(vacf)
    sim.run(tagged_frame, 2)
    del sim
    for obs in (msd, vacf):
        with pytest.raises(RuntimeError, match=r"3 frames.*need 5"):
            _ = obs.curve


def test_ambiguous_displacement_stops_run(tagged_frame, n_atoms):
    tagged_frame["atoms"].insert("vx", np.full(n_atoms, 4.0))  # half the box is 3.4
    sim = atv.md.MD(dt=1, units="lj")
    sim.set_evaluator(atv.md.FixAddForce(0, 0, 0, 1))
    sim.set_observer(atv.md.MSD(dt=1, window=2))
    with pytest.raises(RuntimeError, match=r"msd_async.*(wrap|half)"):
        sim.run(tagged_frame, 1)


def test_correlation_requires_positive_tags(argon_frame):
    sim = atv.md.MD(dt=1, units="lj")
    sim.set_evaluator(atv.md.FixAddForce(0, 0, 0, 1))
    sim.set_observer(atv.md.VACF(dt=1, resolution=1))
    with pytest.raises(RuntimeError, match="positive atom tags"):
        sim.run(argon_frame, 0)


def test_independent_frames_do_not_mix(tagged_frame, bonded_frame):
    sim = atv.md.MD(dt=1, units="lj")
    sim.set_evaluator(atv.md.FixAddForce(0, 0, 0, 1))
    sim.set_observer(atv.md.RDF(3, 6))
    sim.run(tagged_frame, 0)
    with pytest.raises(ValueError, match="same Frame"):
        sim.run(bonded_frame, 0)
    atoms = tagged_frame["atoms"]
    atoms.insert("x", np.asarray(atoms["x"]) + 0.1)
    with pytest.raises(ValueError, match="unedited Frame"):
        sim.run(tagged_frame, 1)


def test_invalid_parameters_and_duplicate_attachment():
    with pytest.raises(ValueError, match="RDF"):
        atv.md.RDF(3, 0)
    with pytest.raises(ValueError, match="dt"):
        atv.md.MSD(0)
    with pytest.raises(ValueError, match="max_lag"):
        atv.md.VACF(1, resolution=0)
    with pytest.raises(ValueError, match="freq"):
        atv.md.MD().set_observer(atv.md.RDF(3, 3, freq=-1))
    obs = atv.md.VACF(1)
    sim = atv.md.MD().set_observer(obs)
    for driver in (sim, atv.md.MD()):
        with pytest.raises(ValueError, match="already attached"):
            driver.set_observer(obs)


@pytest.mark.parametrize("name", ["MSD", "VACF"])
def test_mismatched_capture_interval_fails_before_sampling(name):
    sim = atv.md.MD(dt=0.1, units="metal")
    sim.set_evaluator(atv.md.FixAddForce(0, 0, 0, 1))
    obs = getattr(atv.md, name)(dt=0.1, freq=2)
    sim.set_observer(obs)
    with pytest.raises(ValueError, match="capture stride"):
        sim.build()
    assert obs.n_frames == 0


def test_capture_uses_run_units_across_frame_conversion(tagged_frame, n_atoms):
    tagged_frame.meta["units_style"] = "real"
    tagged_frame["atoms"].insert("vx", np.full(n_atoms, 0.001))  # Å/fs = 1 Å/ps
    sim = atv.md.MD(dt=0.25, units="metal")
    sim.set_evaluator(atv.md.FixAddForce(0, 0, 0, 1))
    msd = atv.md.MSD(dt=0.25, window=1)
    sim.set_observer(msd)
    sim.run(tagged_frame, 1)
    sim.shutdown()
    assert msd.lag_times == [0.0, 0.25]  # ps
    assert msd.curve[1] == pytest.approx(0.25**2)  # Å²
