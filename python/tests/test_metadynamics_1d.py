"""Native CV ownership and hill history across public MD calls."""

import gc
from math import atan2, cos, exp, pi, sin, tan, tau

import atomiverse as atv
import molpy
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


# Laio & Parrinello (PNAS 99, 12562) and Barducci et al. (PRL 100, 020603).
# Python 3.12.3 Decimal.exp, 60 digits, kB = 1.380649e-23 / 1.602176634e-19 eV/K.
# Explicit sums for centers 2, 2.15, 2.35 Å. Each row gives energy and F2x.
_PINS = {
    10: (
        (0.1, 0.07229409224443194, 0.07547188411864465),
        {
            7: (0.14777805244333267, 0.18870990049725184),
            8: (0.1583195271180615, 0.08869128638109762),
            9: (0.10958264865803763, 0.44564413230944944),
            10: (0.14094698426397465, 0.2723166255252385),
            11: (0.16704631065402703, 0.21913493672452838),
        },
    ),
    1: (
        (0.1, 0.1, 0.1),
        {
            7: (0.17548396019890072, 0.18870990049725184),
            8: (0.18517301370609396, 0.06631338089107056),
            9: (0.13403302643562096, 0.5067700767534078),
            10: (0.18227958265425206, 0.3283315672216454),
            11: (0.21254708108836284, 0.24081709594952205),
        },
    ),
}


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
@pytest.mark.parametrize("gamma", [10, 1])
def test_history_restarts_at_phase_two(gamma):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("mass", np.ones(2))
    for axis in "xyz":
        atoms.insert(axis, np.full(2, 5.0))
        atoms.insert("v" + axis, np.zeros(2))
    frame["atoms"] = atoms
    heights, pins = _PINS[gamma]

    def segment(history=None):
        bias = atv.bias.Metadynamics1D(atv.bias.DistanceCV(1, 2), 0.1, 0.2, 300, gamma, 3)
        if history is not None:
            bias.set_history(history)
        md = atv.md.MD(units="metal")
        md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
        md.set_evaluator(bias)
        return md, bias

    def probe(driver, bias, f, steps, calls, distance):
        direction = (3, 0, 0) if calls == 9 else (2, -1, 2)
        for axis, component in zip("xyz", direction, strict=True):
            f["atoms"][axis][1] = 5 + distance * component / 3
        driver.run(f, steps)
        h = bias.history()
        count = (calls - 1) // 3
        assert h.production_calls == calls and h.phase == calls % 3
        assert bias.n_hills() == count
        assert h.centers == pytest.approx((2, 2.15, 2.35)[:count], rel=1e-8)
        assert h.heights == pytest.approx(heights[:count], rel=1e-8)
        assert h.widths == (0.2,) * count
        assert bias.last_cv() == pytest.approx(distance, rel=1e-8)
        energy, fx = (0.1, 0) if calls == 4 else pins[calls]
        for value in (f.meta["energy"], bias.last_bias_energy()):
            assert value == pytest.approx(energy, rel=1e-8)
        for axis, component in zip("xyz", direction, strict=True):
            force = fx * component / direction[0]
            assert f["atoms"]["f" + axis] == pytest.approx([-force, force], rel=1e-8, abs=1e-10)

    md, bias = segment()
    probe(md, bias, frame, 4, 4, 2)
    probe(md, bias, frame, 3, 7, 2.15)
    probe(md, bias, frame, 1, 8, 2.10)
    h = bias.history()
    assert (h.cv_kind, h.tags, h.units_style, h.reference, h.cv_units) == ("distance", (1, 2), "metal", None, "length")
    rebuilt = atv.bias.MetadynamicsHistory1D(
        h.centers,
        h.heights,
        h.sigma,
        h.height,
        h.temperature,
        h.bias_factor,
        h.pace,
        h.production_calls,
        h.cv_kind,
        h.tags,
        h.units_style,
        h.reference,
    )
    copied = frame.copy()
    for driver, term, f in [(md, bias, frame), (*segment(rebuilt), copied)]:
        for _ in range(2):
            probe(driver, term, f, 0, 8, 2.10)
        for calls, distance in enumerate((2.25, 2.35, 2.28), 9):
            probe(driver, term, f, 1, calls, distance)
    driver.run(copied.copy(), 0)
    assert term.n_hills() == term.history().production_calls == 0
    del md, bias
    gc.collect()
    assert h.production_calls == 8 and len(h.centers) == 2
    with pytest.raises(AttributeError):
        h.phase = 0
    with pytest.raises(TypeError):
        h.heights[0] = 0


@needs("ATV_BUILD_PATH")
def test_set_history_rejects_changed_coordinate_or_parameters():
    h = atv.bias.MetadynamicsHistory1D((2,), (0.1,), 0.2, 0.1, 300, 10, 3, 4, "distance", (1, 2), "metal")
    cv = atv.bias.DistanceCV(1, 2)
    for other in (atv.bias.DistanceCV(2, 1), atv.bias.DistanceCV(1, 3), atv.bias.AngleCV(1, 2, 3)):
        with pytest.raises(ValueError, match="CV"):
            atv.bias.Metadynamics1D(other, 0.1, 0.2, 300, 10, 3).set_history(h)
    for index, replacement in enumerate((0.11, 0.3, 301, 11, 4)):
        params = [0.1, 0.2, 300, 10, 3]
        params[index] = replacement
        with pytest.raises(ValueError, match="parameters"):
            atv.bias.Metadynamics1D(cv, *params).set_history(h)


@needs("ATV_BUILD_PATH")
def test_history_validates_descriptor_and_reduced_scales():
    fields = {
        "centers": (),
        "heights": (),
        "sigma": 0.2,
        "height": 0.1,
        "temperature": 300,
        "bias_factor": 10,
        "pace": 3,
        "production_calls": 0,
        "cv_kind": "distance",
        "tags": (1, 2),
        "units_style": "lj",
    }
    reference = ("argon", 6.63e-26, 3.4e-10, 1.65e-21)
    h = atv.bias.MetadynamicsHistory1D(**fields, reference=reference)
    assert h.reference == reference
    assert not h.periodic
    with pytest.raises(ValueError, match="dihedral"):
        atv.bias.MetadynamicsHistory1D(**fields, periodic=True)
    with pytest.raises(TypeError):
        h.reference[0] = "other"
    for invalid in (
        {"tags": (1, 1)},
        {"tags": (1,)},
        {"cv_kind": "angle"},
        {"units_style": "unknown"},
        {"reference": ("argon", 0, 1, 1)},
        {"reference": reference, "units_style": "metal"},
        {"sigma": np.nan},
        {"pace": 0},
        {"temperature": np.inf},
        {"height": -1},
        {"bias_factor": 0},
    ):
        with pytest.raises(ValueError, match=r"tags|tag count|style|reference|parameters"):
            atv.bias.MetadynamicsHistory1D(**(fields | invalid))


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
def test_history_survives_failed_initial_distance(argon_frame):
    atoms = argon_frame["atoms"]
    atoms.insert("tag", np.arange(10, 18, dtype=np.int32))
    for axis in "xyz":
        atoms[axis][1] = atoms[axis][0]
    bias = atv.bias.Metadynamics1D(atv.bias.DistanceCV(10, 11), 0.1, 0.2, 300, pace=3)
    saved = atv.bias.MetadynamicsHistory1D((1,), (0.1,), 0.2, 0.1, 300, 10, 3, 6, "distance", (10, 11), "lj")
    bias.set_history(saved)
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    md.set_evaluator(bias)
    with pytest.raises(RuntimeError, match="zero separation"):
        md.run(argon_frame, 0)

    argon_frame["atoms"]["x"][1] += 1
    md.run(argon_frame, 0)
    assert bias.history().production_calls == saved.production_calls
    assert bias.last_bias_energy() == pytest.approx(0.1)
    md.run(argon_frame, 1)
    assert bias.history().centers == pytest.approx((1, 1))


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
def test_history_requires_matching_units(argon_frame):
    argon_frame["atoms"].insert("tag", np.arange(10, 18, dtype=np.int32))
    term = atv.bias.Metadynamics1D(atv.bias.DistanceCV(10, 11), 0.1, 0.2, 300, pace=3)
    term.set_history(
        atv.bias.MetadynamicsHistory1D((2,), (0.1,), 0.2, 0.1, 300, 10, 3, 4, "distance", (10, 11), "metal")
    )
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    driver.set_evaluator(term)
    with pytest.raises(ValueError, match="units"):
        driver.run(argon_frame, 0)


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
@pytest.mark.parametrize("kind,tags", [("angle", (10, 11, 12)), ("dihedral", (10, 11, 12, 13))])
def test_history_angular_round_trip(argon_frame, kind, tags):
    argon_frame["atoms"].insert("tag", np.arange(10, 18, dtype=np.int32))
    # Successive unit bonds along x, y and z give a right angle and positive right torsion.
    for axis, column in zip("xyz", ((0, 1, 1, 1), (0, 0, 1, 1), (0, 0, 0, 1)), strict=True):
        argon_frame["atoms"][axis][:4] = column
    cv = getattr(atv.bias, kind.title() + "CV")(*tags)
    saved = None
    for steps in (4, 0):
        term = atv.bias.Metadynamics1D(cv, 0.1, 0.2, 300, pace=3)
        if saved is not None:
            term.set_history(saved)
        driver = atv.md.MD(units="lj")
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
        driver.set_evaluator(term)
        driver.run(argon_frame.copy(), steps)
        h = term.history()
        assert (h.cv_kind, h.tags, h.cv_units) == (kind, tags, "radians")
        assert h.centers == pytest.approx((np.pi / 2,))
        assert h.heights == (0.1,) and h.production_calls == 4
        assert term.last_bias_energy() == pytest.approx(0.1)
        saved = h


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
def test_history_preserves_periodic_torsion_across_cut():
    cv = atv.bias.DihedralCV(1, 2, 3, 4)
    bias = atv.bias.Metadynamics1D(cv, 0.1, 0.25, 300, pace=1, periodic=True)
    md = atv.md.MD(dt=0.0, units="metal")
    md.set_evaluator(bias)
    md.run(torsion_frame(0.125), 2)
    h = bias.history()
    assert h.periodic and h.centers == pytest.approx((atan2(0.125, -1),))
    fields = (
        h.heights,
        h.sigma,
        h.height,
        h.temperature,
        h.bias_factor,
        h.pace,
        h.production_calls,
        h.cv_kind,
        h.tags,
        h.units_style,
        h.reference,
    )
    with pytest.raises(ValueError, match="centers"):
        atv.bias.MetadynamicsHistory1D((tau,), *fields, periodic=True)
    saved = atv.bias.MetadynamicsHistory1D(h.centers, *fields, periodic=h.periodic)
    with pytest.raises(ValueError, match="parameters"):
        atv.bias.Metadynamics1D(cv, 0.1, 0.25, 300, pace=1).set_history(saved)
    continued = atv.bias.Metadynamics1D(cv, 0.1, 0.25, 300, pace=1, periodic=True)
    continued.set_history(saved)
    driver = atv.md.MD(dt=0.0, units="metal")
    driver.set_evaluator(continued)
    frame = torsion_frame(-0.125)
    driver.run(frame, 0)
    # The two azimuths straddle the cut symmetrically about pi.
    delta = 2 * atan2(0.125, 1)
    energy = 0.1 * exp(-0.5 * (delta / 0.25) ** 2)
    check_torsion(frame, continued, -0.125, energy, energy * delta / 0.25**2)
    assert continued.history().production_calls == 2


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
