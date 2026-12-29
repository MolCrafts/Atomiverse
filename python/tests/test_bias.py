"""Typed umbrella construction and native driver ownership."""

import gc
from math import atan2, cos, exp, pi, sin, sqrt, tau

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs
from _torsion import check_torsion, torsion_frame


@pytest.fixture
def tagged(argon_frame):
    argon_frame["atoms"].insert("tag", np.arange(10, 18, dtype=np.int32))
    return argon_frame


@needs("ATV_BUILD_PATH")
@pytest.mark.parametrize(
    "name,tags",
    [("DistanceCV", (1, 1)), ("AngleCV", (1, 2, 1)), ("DihedralCV", (1, 2, 3, 1))],
)
def test_distinct_tags(name, tags):
    with pytest.raises(ValueError, match="tags"):
        getattr(atv.bias, name)(*tags)


@needs("ATV_BUILD_PATH")
def test_window_arguments():
    cv = atv.bias.DistanceCV(tag_i=10, tag_j=11)
    for k in (0, -1, np.nan):
        with pytest.raises(ValueError, match="k must"):
            atv.bias.HarmonicBias(cv, k, 0)
    with pytest.raises(TypeError):
        atv.bias.HarmonicBias((10, 11), 1, 0)
    with pytest.raises(TypeError):
        atv.bias.AngleCV(1, "2", 3)
    bias = atv.bias.HarmonicBias(cv=cv, k=2, center=1)
    assert bias.device == "cpu"
    with pytest.raises(AttributeError):
        bias.device = "cuda"
    with pytest.raises(ValueError, match="does not match"):
        atv.single_point(None, bias, device="cuda")


@needs("ATV_BUILD_PATH")
def test_missing_tag(tagged):
    bias = atv.bias.HarmonicBias(atv.bias.DistanceCV(10, 18), 1, 0)
    with pytest.raises(RuntimeError, match="missing tag"):
        atv.Evaluate(units="lj").set_evaluator(bias).run(tagged)


@needs("ATV_BUILD_PATH")
def test_windows_share_coordinate_and_add(tagged):
    cv = atv.bias.DistanceCV(10, 11)
    first = atv.bias.HarmonicBias(cv, 2, 2.4)
    second = atv.bias.HarmonicBias(cv, 4, 2.4)
    del cv
    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(first).set_evaluator(second).run(tagged)
    assert first.last_cv() == pytest.approx(3.4)
    assert first.last_bias_energy() == pytest.approx(1)
    assert second.last_bias_energy() == pytest.approx(2)
    assert tagged.meta["energy"] == pytest.approx(3)
    np.testing.assert_allclose(np.abs(tagged["atoms"]["fz"][:2]), [6, 6])


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
def test_md_retains_temporary_right_angle(tagged):
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    driver.set_evaluator(atv.bias.HarmonicBias(atv.bias.AngleCV(10, 11, 13), 2, 0))
    gc.collect()
    driver.run(tagged, 0)
    assert tagged.meta["energy"] == pytest.approx((pi / 2) ** 2)


@needs("ATV_BUILD_PATH")
def test_planar_torsion(tagged):
    bias = atv.bias.HarmonicBias(atv.bias.DihedralCV(10, 11, 13, 12), 2, -0.5)
    atv.Evaluate(units="lj").set_evaluator(bias).run(tagged)
    assert bias.last_cv() == pytest.approx(0, abs=1e-14)
    assert bias.last_bias_energy() == pytest.approx(0.25)


@needs("ATV_BUILD_PATH")
def test_tilted_trans_torsion(tagged):
    a = np.array([1.125 + 10 * 2**-30, 0.5, 1.25])
    c = np.array([0.75, 1.5, -0.5])
    xyz = np.array([a, np.zeros(3), c, c - 1.5 * a])
    bias = atv.bias.HarmonicBias(atv.bias.DihedralCV(10, 11, 12, 13), 2, -0.5)
    driver = atv.Evaluate(units="lj").set_evaluator(bias)
    for stride in (1, -1):
        atoms = molpy.Block()
        atoms.insert("tag", np.arange(10, 14, dtype=np.int32)[::stride].copy())
        atoms.insert("mass", np.ones(4))
        atoms.insert("atomic_number", np.full(4, 18, dtype=np.uint32))
        atoms.insert("type_id", np.ones(4, dtype=np.uint32))
        for axis, values in zip("xyz", xyz[::stride].T, strict=True):
            atoms.insert(axis, values.copy())
        tagged["atoms"] = atoms
        driver.run(tagged)
        assert bias.last_cv() == pi
        assert tagged.meta["energy"] == pytest.approx((pi + 0.5) ** 2)


@needs("ATV_BUILD_PATH")
@pytest.mark.parametrize("image", [0, 20])
def test_trans_after_bond_subtraction(image):
    # x = y + z exactly, but D.x - C.x rounds. Move C by a lattice
    # vector as well, so both adjacent bonds require minimum imaging.
    t = -5 * 2**-53
    trans = 0.5 + t
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    bias = atv.bias.HarmonicBias(atv.bias.DihedralCV(1, 2, 3, 4), 2, 0.5)
    driver = atv.Evaluate(units="metal").set_evaluator(bias)
    for x in (np.nextafter(trans, 0), trans, np.nextafter(trans, 1)):
        atoms = molpy.Block()
        atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
        atoms.insert("mass", np.ones(4))
        xyz = [(1, 1, 0), (0, 0, 0), (2 + image, 0, 2), (x, -0.5 + t, 1)]
        for axis, values in zip("xyz", zip(*xyz, strict=True), strict=True):
            atoms.insert(axis, np.array(values, float))
        frame["atoms"] = atoms
        driver.run(frame)
        expected = -pi if x > trans else pi
        assert bias.last_cv() == expected
        assert bias.last_bias_energy() == (expected - 0.5) ** 2


@needs("ATV_BUILD_PATH")
@pytest.mark.parametrize("image", [0, 20])
def test_collinear_angle_after_bond_subtraction(image):
    # The imaged legs are (1-t, 1, 0) and exactly -3 times that vector.
    t = 2.0**-53
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    atoms.insert("mass", np.ones(3))
    atoms.insert("x", np.array([1.0 + image, t, -3 + 4 * t]))
    atoms.insert("y", np.array([1.0, 0.0, -3.0]))
    atoms.insert("z", np.zeros(3))
    frame["atoms"] = atoms
    bias = atv.bias.HarmonicBias(atv.bias.AngleCV(1, 2, 3), 1, 0)
    atv.Evaluate(units="metal").set_evaluator(bias).run(frame)
    assert bias.last_cv() == pi
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], 0)


def _rmsd_frame(tags, xyz):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(24.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("tag", np.array(tags, dtype=np.int32))
    atoms.insert("mass", np.ones(len(tags)))
    for axis, values in zip("xyz", np.asarray(xyz, float).reshape(-1, 3).T, strict=True):
        atoms.insert(axis, values.copy())
        atoms.insert("v" + axis, np.zeros(len(tags)))
    frame["atoms"] = atoms
    return frame


@needs("ATV_BUILD_PATH")
def test_rmsd_reference_errors(argon_frame):
    with pytest.raises(RuntimeError, match=r"expected a molpy\.Frame"):
        atv.bias.RmsdCV([1, 2])
    with pytest.raises(ValueError, match=r"atoms\.tag"):
        atv.bias.RmsdCV(argon_frame)
    with pytest.raises(RuntimeError, match="missing or empty"):
        atv.bias.RmsdCV(_rmsd_frame([], []))
    with pytest.raises(RuntimeError, match="duplicate atom tag"):
        atv.bias.RmsdCV(_rmsd_frame([1, 1], np.zeros((2, 3))))
    with pytest.raises(ValueError, match="finite reference positions"):
        atv.bias.RmsdCV(_rmsd_frame([1], [[0, np.nan, 0]]))


@needs("ATV_BUILD_PATH")
def test_rmsd_window_copies_reference_and_fits_proper_rotations():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]])
    reference = _rmsd_frame([7, 2, 8, 4], xyz)
    cv = atv.bias.RmsdCV(reference=reference)
    reference["atoms"] = _rmsd_frame([9], [[0, 0, 0]])["atoms"]
    del reference
    gc.collect()
    first = atv.bias.HarmonicBias(cv=cv, k=2, center=0.5)
    second = atv.bias.HarmonicBias(cv, 4, 1)
    del cv
    gc.collect()
    driver = atv.Evaluate(units="metal").set_evaluator(first).set_evaluator(second)
    rotated = xyz[:, [1, 0, 2]] * [-1, 1, 1] + 5
    current = _rmsd_frame([4, 8, 2, 7, 99], np.vstack([rotated[::-1], [11, 8, 9]]))
    driver.run(current)
    assert first.last_cv() == second.last_cv() == 0
    assert first.last_bias_energy() == pytest.approx(0.25)
    assert second.last_bias_energy() == pytest.approx(2)
    assert current.meta["energy"] == pytest.approx(2.25)
    for axis in "xyz":
        np.testing.assert_array_equal(current["atoms"]["f" + axis], 0)
    driver.run(_rmsd_frame([7, 2, 8, 4], xyz * [-1, 1, 1]))
    assert first.last_cv() > 0


@needs("ATV_BUILD_PATH")
def test_rmsd_driver_retains_window_and_checks_current_tags():
    xyz = [[0, 0, 0], [2, 0, 0]]
    driver = atv.Evaluate(units="metal")
    driver.set_evaluator(atv.bias.HarmonicBias(atv.bias.RmsdCV(_rmsd_frame([3, 5], xyz)), 2, 1))
    gc.collect()
    current = _rmsd_frame([3, 5], xyz)
    driver.run(current)
    assert current.meta["energy"] == pytest.approx(1)
    with pytest.raises(ValueError, match="all reference tags"):
        driver.run(_rmsd_frame([3, 6], xyz))
    with pytest.raises(RuntimeError, match="duplicate atom tag"):
        driver.run(_rmsd_frame([3, 3], xyz))


@needs("ATV_BUILD_PATH")
def test_rmsd_converts_si_reference_to_angstroms():
    reference = _rmsd_frame([3, 5], [[0, 0, 0], [2e-10, 0, 0]])
    reference.meta["units_style"] = "si"
    window = atv.bias.HarmonicBias(atv.bias.RmsdCV(reference), 2, 0.5)
    current = _rmsd_frame([5, 3], [[4, 0, 0], [0, 0, 0]])
    atv.Evaluate(units="metal").set_evaluator(window).run(current)
    assert window.last_cv() == pytest.approx(1)
    assert current.meta["energy"] == pytest.approx(0.25)


@needs("ATV_BUILD_PATH")
def test_rmsd_reused_driver_refreshes_geometry_and_recovers_after_bad_tags():
    reference = _rmsd_frame([3, 5], [[0, 0, 0], [2, 0, 0]])
    window = atv.bias.HarmonicBias(atv.bias.RmsdCV(reference), 2, 0)
    driver = atv.Evaluate(units="metal").set_evaluator(window)
    driver.run(reference)
    current = _rmsd_frame([5, 3], [[4, 0, 0], [0, 0, 0]])
    driver.run(current)
    assert current.meta["energy"] == pytest.approx(1)
    np.testing.assert_allclose(current["atoms"]["fx"], [-1, 1])
    with pytest.raises(RuntimeError, match="duplicate atom tag"):
        driver.run(_rmsd_frame([3, 3], np.zeros((2, 3))))
    driver.run(reference)
    assert reference.meta["energy"] == 0
    np.testing.assert_array_equal(reference["atoms"]["fx"], 0)


@needs("ATV_BUILD_PATH")
def test_rmsd_uniform_dilation_with_unselected_endpoints():
    # Dilation preserves the optimal orientation. With k=N the force
    # equals the negative centered displacement, including the scalar tail.
    tags = np.arange(1, 18)
    xyz = np.column_stack((tags, tags % 3, tags % 5)).astype(float)
    xyz -= xyz.mean(axis=0)
    window = atv.bias.HarmonicBias(atv.bias.RmsdCV(_rmsd_frame(tags, xyz)), len(tags), 0)
    current = _rmsd_frame(np.arange(19), np.pad(2 * xyz, ((1, 1), (0, 0))))
    atv.Evaluate(units="metal").set_evaluator(window).run(current)
    assert window.last_bias_energy() == pytest.approx(0.5 * np.sum(xyz**2))
    for axis, expected in zip("xyz", xyz.T, strict=True):
        np.testing.assert_allclose(current["atoms"]["f" + axis], np.pad(-expected, 1), atol=1e-12, rtol=1e-12)


@needs("ATV_BUILD_PATH")
@pytest.mark.parametrize("u", [-0.25, 0.25])
@pytest.mark.parametrize("t", [-0.25, -0.125, 0.0, 0.125, 0.25])
def test_window_signed_torsion(u, t):
    frame = torsion_frame(t)
    cv = atv.bias.DihedralCV(1, 2, 3, 4)
    for options in ({}, {"periodic": False}, {"periodic": True}):
        periodic = options.get("periodic", False)
        for turn in range(-2, 3) if periodic else (0,):
            center = atan2(u, -1) + turn * tau
            window = atv.bias.HarmonicBias(cv, 2, center, **options)
            assert window.periodic is periodic
            atv.Evaluate(units="metal").set_evaluator(window).run(frame)
            d = atan2(t, -1) - center
            if periodic:
                d = 0.0 if t == u else atan2(sin(d), cos(d))
            check_torsion(frame, window, t, d * d, -2 * d)


@needs("ATV_BUILD_PATH")
@pytest.mark.parametrize("center", [-pi, pi])
@pytest.mark.parametrize("z", [-(2**-53), 0.0, 2**-53])
def test_periodic_window_force_at_rounded_half_turn(center, z):
    frame = torsion_frame(0)
    frame["atoms"]["y"][3] = 6
    frame["atoms"]["z"][:] = [0, 0, 0, z]
    window = atv.bias.HarmonicBias(atv.bias.DihedralCV(1, 2, 3, 4), 2, center, periodic=True)
    atv.Evaluate(units="metal").set_evaluator(window).run(frame)
    # Azimuth from the negative y axis, with ds/dz_1 = -1.
    d = atan2(-z, -1) if z else pi
    assert window.last_cv() == z
    assert frame["atoms"]["fz"][0] == pytest.approx(2 * d, rel=1e-12)


@needs("ATV_BUILD_PATH")
def test_periodic_window_arguments():
    cv = atv.bias.DihedralCV(1, 2, 3, 4)
    with pytest.raises(TypeError):
        atv.bias.HarmonicBias(atv.bias.AngleCV(1, 2, 3), 2, 0, periodic=True)
    with pytest.raises(TypeError):
        atv.bias.HarmonicBias(cv, 2, 0, True)
    with pytest.raises(ValueError, match="finite"):
        atv.bias.HarmonicBias(cv, 2, np.nan, periodic=True)
    bias = atv.bias.HarmonicBias(cv, 2, 0, periodic=True)
    with pytest.raises(AttributeError):
        bias.periodic = False


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
@pytest.mark.parametrize("gamma", [1, 10])
@pytest.mark.parametrize("turn", [False, True])
def test_rmsd_metadynamics_dilation(gamma, turn):
    # Equal weights, centered q with mean square radius 7 Å². A positive dilation
    # preserves the optimal rotation, so the fitted residual is (a-1) R q.
    q = np.array([[1, 0, 0], [0, 2, 0], [0, 0, 3], [-1, -2, -3]])
    reference = _rmsd_frame([7, 2, 8, 4], q)
    cv = atv.bias.RmsdCV(reference)
    reference["atoms"]["x"][:] = 0
    bias = atv.bias.Metadynamics1D(cv, height=0.1, sigma=0.25, temperature=300, bias_factor=gamma, pace=2)
    del cv, reference
    md = atv.md.MD(units="metal")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    md.set_evaluator(bias)
    tags = [4, 99, 8, 2, 7]
    p = np.insert(q[::-1], 1, 0, axis=0)
    if turn:
        p = p[:, [1, 0, 2]] * [-1, 1, 1]
    frame = _rmsd_frame(tags, 10 + p)
    frame["atoms"]["x"][1] = 18
    frame["atoms"]["y"][1] = 16
    frame["atoms"]["z"][1] = 15

    # At a=1±1/8, s²/(2 sigma²)=7/8 and -V'(s) grad(s) = ±V R q/2.
    # Barducci et al., PRL 100, 020603 (2008), with exact SI kB and e.
    tail = exp(-7 / 8)
    v = 0.1 * tail
    kt = 300 * 1.380649e-23 / 1.602176634e-19
    h = 0.1 if gamma == 1 else 0.1 * exp(-v / ((gamma - 1) * kt))
    for steps, a, hills, energy, height in (
        (2, 1, 0, 0, 0),
        (1, 1, 1, 0.1, 0.1),
        (0, 1.125, 1, v, 0),
        (1, 1.125, 1, v, 0),
        (1, 1.125, 2, v + h, h),
        (0, 0.875, 2, v + h, 0),
        (0, 1, 2, 0.1 + h * tail, 0),
    ):
        for axis, column in zip("xyz", p.T, strict=True):
            frame["atoms"][axis][column != 0] = 10 + a * column[column != 0]
        previous = bias.last_bias_energy()
        md.run(frame, steps)
        assert frame.meta["units_style"] == "metal"
        assert bias.n_hills() == hills
        np.testing.assert_array_equal(frame["atoms"]["tag"], tags)
        force = np.sign(a - 1) * (v / 2) * p
        virial = (a * p).T @ force
        actual = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
        for got, expected in (
            (bias.last_cv(), abs(a - 1) * sqrt(7)),
            (bias.last_bias_energy(), energy),
            (frame.meta["energy"], energy),
            (actual, force),
            (frame.meta["stress"], virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
        ):
            assert np.all(
                np.abs(np.asarray(got) - expected)
                <= np.where(np.asarray(expected) == 0, 1e-10, 1e-8 * np.abs(expected))
            )
        if height:
            assert bias.last_bias_energy() - previous == pytest.approx(height, rel=1e-8, abs=0)


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
@pytest.mark.parametrize("dt", [0.0, 0.001])
def test_rmsd_metadynamics_continues_sorted_trajectory(dt):
    # Deliberately interleave opposite corners. The neighbor list may reorder
    # the atoms, but the caller sees the original tags after every chunk.
    xyz = np.array([[17, 17, 17], [3, 3, 3], [17, 3, 17], [3, 17, 3], [17, 17, 3]])
    tags = [4, 99, 8, 2, 7]
    initial = _rmsd_frame(tags, xyz)
    initial["atoms"]["vx"][:] = [1, 0, 3, -4, 2]
    reference = _rmsd_frame([7, 2, 8, 4], xyz[[4, 3, 2, 0]])
    results = []
    for chunks in ((7,), (2, 1, 0, 2, 2)):
        frame = initial.copy()
        bias = atv.bias.Metadynamics1D(atv.bias.RmsdCV(reference), 0.1, 0.25, 300, pace=2)
        md = atv.md.MD(units="metal")
        md.set_integrator(atv.md.integrator.VelocityVerlet(dt))
        md.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))
        md.set_evaluator(bias)
        total = 0
        for steps in chunks:
            md.run(frame, steps)
            total += steps
            assert bias.n_hills() == (total - 1) // 2
            np.testing.assert_array_equal(frame["atoms"]["tag"], tags)
        assert (bias.last_cv() > 0) == (dt > 0)
        results.append(
            np.concatenate(
                [
                    [bias.last_cv(), bias.last_bias_energy(), frame.meta["energy"]],
                    frame.meta["stress"],
                    *(frame["atoms"][prefix + axis].copy() for prefix in ("", "v", "f") for axis in "xyz"),
                ]
            )
        )
        md.run(frame.copy(), 0)
        assert bias.n_hills() == bias.last_bias_energy() == 0
    np.testing.assert_allclose(*results, rtol=1e-10, atol=1e-12)


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
def test_rmsd_metadynamics_requires_unique_current_tags():
    xyz = [[2, 2, 2], [3, 2, 2]]
    bias = atv.bias.Metadynamics1D(atv.bias.RmsdCV(_rmsd_frame([3, 5], xyz)), 0.1, 0.25, 300)
    md = atv.md.MD(units="metal")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    md.set_evaluator(bias)
    with pytest.raises(ValueError, match="all reference tags"):
        md.run(_rmsd_frame([3, 6], xyz), 0)
    with pytest.raises(RuntimeError, match="duplicate atom tag"):
        md.run(_rmsd_frame([3, 3], xyz), 0)
