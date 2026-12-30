"""Tagged flat-bottom and one-sided harmonic restraints."""

from math import cos, pi, sin

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs


def _frame(tags, xyz):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(40.0)
    frame.meta["units_style"] = "real"
    atoms = molpy.Block()
    atoms.insert("tag", np.array(tags, dtype=np.int32))
    atoms.insert("mass", np.full(len(tags), 12.0))
    for axis, x in zip("xyz", np.asarray(xyz, float).T, strict=True):
        atoms.insert(axis, x.copy())
    frame["atoms"] = atoms
    return frame


# OpenMM 8.6.1.dev-b399af4 Reference, periodic CustomBondForce / CustomAngleForce.
# k=2 in kcal/mol per squared Å or radian. Expression in kJ/mol, nm and rad:
# 0.5*k_native*(max(0,L-q)^2+max(0,q-H)^2), omitting absent walls.
# k_native = 836.8 for r and 8.368 for theta. Inputs below in a 40 Å cube.
# State potential energy, forces and six entries of b.T @ F (local unwrapped
# arms b at atom 0 for a bond or the vertex for an angle). Single walls
# gave the same active entries. All remaining states are zero to roundoff.
_ACTIVE = {
    ("bond", 2.5): (
        6.25,
        [
            [-1.6666666666666798, 3.333333333333342, -3.333333333333342],
            [1.6666666666666798, -3.333333333333342, 3.333333333333342],
        ],
        [
            1.3888888888888997,
            5.55555555555557,
            5.55555555555557,
            -2.777777777777785,
            2.777777777777785,
            -5.55555555555557,
        ],
    ),
    ("bond", 12.5): (
        6.25,
        [
            [1.6666666666666594, -3.3333333333333224, 3.333333333333321],
            [-1.6666666666666594, 3.3333333333333224, -3.333333333333321],
        ],
        [
            -6.9444444444444136,
            -27.777777777777683,
            -27.777777777777672,
            13.888888888888841,
            -13.888888888888836,
            27.777777777777672,
        ],
    ),
    ("angle", 0.5): (
        0.25,
        [
            [0, -0.3000000000000019, -0.4],
            [0.23971276930210197, 0.03672523143288798, 0.048966975243850325],
            [-0.23971276930210197, 0.26327476856711385, 0.35103302475614967],
        ],
        [
            -0.4207354924039491,
            0.15146477726542254,
            0.26927071513852735,
            -0.13790930823955824,
            -0.1838790776527431,
            0.2019530363538955,
        ],
    ),
    ("angle", 2.5): (
        0.25,
        [
            [0, 0.3000000000000002, 0.4000000000000001],
            [-0.2992360720519783, -0.5403430846640802, -0.7204574462187733],
            [0.2992360720519783, 0.24034308466408003, 0.3204574462187732],
        ],
        [
            -0.4794621373315693,
            0.17260636943936486,
            0.3068557678922041,
            0.2149013443610327,
            0.28653512581471013,
            0.23014182591915305,
        ],
    ),
}


@needs("ATV_BUILD_PATH")
@pytest.mark.parametrize("mode", ["both", "lower", "upper"])
@pytest.mark.parametrize("kind", ["bond", "angle"])
def test_periodic_window(mode, kind):
    if kind == "bond":
        tags = [17, 4]
        cv = atv.bias.DistanceCV(*tags)
        lo, hi = 5.0, 10.0
    else:
        tags = [17, 4, 81]
        cv = atv.bias.AngleCV(*tags)
        lo, hi = 1.0, 2.0
    window = atv.bias.HarmonicBias(
        cv, k=2, lower=None if mode == "upper" else lo, upper=None if mode == "lower" else hi
    )
    driver = atv.Evaluate(units="real").set_evaluator(window)
    for q in np.arange(1, 6) * lo / 2:
        if kind == "bond":
            direction = np.array([1.0, 0.0, 0.0]) if q in (lo, hi) else np.array([1.0, -2.0, 2.0]) / 3
            b = np.array([np.zeros(3), q * direction])
        else:
            b = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2 * cos(q), 1.2 * sin(q), 1.6 * sin(q)]])
        xyz = (b + np.array([39.5, 0.25, 39.5])) % 40
        energy, forces, virial = _ACTIVE.get((kind, q), (0, np.zeros_like(b), np.zeros(6)))
        if (mode == "lower" and q > hi) or (mode == "upper" and q < lo):
            energy, forces, virial = 0, np.zeros_like(b), np.zeros(6)
        for stride in (1, -1):
            if stride == -1:
                xyz[0] += [40.0, 0.0, -40.0]
            frame = _frame(tags[::stride], xyz[::stride])
            driver.run(frame)
            actual = np.column_stack([frame["atoms"]["f" + c] for c in "xyz"])
            got = np.r_[
                window.last_cv(),
                window.last_bias_energy(),
                frame.meta["energy"],
                actual[::stride].ravel(),
                frame.meta["stress"],
            ]
            expected = np.r_[q, energy, energy, np.ravel(forces), virial]
            np.testing.assert_array_less(
                np.abs(got - expected), np.where(expected == 0, 1e-10, 1e-8 * np.abs(expected))
            )


@needs("ATV_BUILD_PATH")
def test_bounds_and_center():
    cv = atv.bias.DistanceCV(17, 4)
    for bounds in ({}, {"lower": 2, "upper": 2}, {"lower": 3, "upper": 1}):
        with pytest.raises(ValueError, match="HarmonicBias"):
            atv.bias.HarmonicBias(cv, 2, **bounds)
    for bad in [np.nan, np.inf, -np.inf]:
        for key in ("lower", "upper", "center"):
            with pytest.raises(ValueError, match="HarmonicBias"):
                atv.bias.HarmonicBias(cv, 2, **{key: bad})
    for k in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError, match="HarmonicBias"):
            atv.bias.HarmonicBias(cv, k, lower=1)
    with pytest.raises(TypeError):
        atv.bias.HarmonicBias(cv, 2, center=1, upper=2)
    with pytest.raises(TypeError):
        atv.bias.HarmonicBias(cv, 2, 1, 2)
    point = atv.bias.HarmonicBias(cv, 2, 1)
    assert point.lower == point.upper == 1
    wall = atv.bias.HarmonicBias(cv, k=2, upper=1.5)
    assert (wall.k, wall.lower, wall.upper) == (2, None, 1.5)
    with pytest.raises(AttributeError):
        wall.upper = 3


@needs("ATV_BUILD_PATH")
def test_windows_retains_live_diagnostics():
    cv = atv.bias.DistanceCV(17, 4)
    wall = atv.bias.HarmonicBias(cv, 2, lower=4)
    group = atv.bias.HarmonicWindows([wall, atv.bias.HarmonicBias(cv, 4, upper=2), wall])
    windows = group.windows
    assert isinstance(windows, tuple)
    assert windows[0] is windows[2] is wall
    with pytest.raises(AttributeError):
        group.windows = ()

    frame = _frame([17, 4], [[0, 0, 0], [3, 0, 0]])
    atv.Evaluate(units="real").set_evaluator(group).run(frame)
    # At r = 3 both walls are one unit from the bound, so U = k/2 per entry.
    assert [w.last_cv() for w in windows] == pytest.approx([3, 3, 3], rel=1e-8)
    assert [w.last_bias_energy() for w in windows] == pytest.approx([1, 2, 1], rel=1e-8)
    assert frame.meta["energy"] == pytest.approx(4, rel=1e-8)


@needs("ATV_BUILD_PATH")
def test_group_rechecks_tags_and_refreshes_positions():
    distance = atv.bias.HarmonicBias(atv.bias.DistanceCV(1, 2), 2, upper=1)
    angle = atv.bias.HarmonicBias(atv.bias.AngleCV(1, 2, 3), 2, lower=pi)
    group = atv.bias.HarmonicWindows([distance, angle])
    driver = atv.Evaluate(units="real").set_evaluator(group)
    # Right angle with one arm along x. Only the distance contributes along x at atom 1.
    for tags, arm in [([1, 2, 3], 2), ([1, 2, 3], 3), ([3, 1, 2], 4)]:
        xyz = {1: [arm, 0, 0], 2: [0, 0, 0], 3: [0, 1, 0]}
        frame = _frame(tags, [xyz[tag] for tag in tags])
        driver.run(frame)
        assert frame.meta["energy"] == pytest.approx((arm - 1) ** 2 + (pi / 2) ** 2, rel=1e-8)
        assert frame["atoms"]["fx"][tags.index(1)] == pytest.approx(-2 * (arm - 1), rel=1e-8)
        assert angle.last_cv() == pytest.approx(pi / 2, rel=1e-8)
    with pytest.raises(RuntimeError, match="missing tag"):
        driver.run(_frame([3, 4, 2], [[0, 1, 0], [4, 0, 0], [0, 0, 0]]))
    driver.run(frame)
    assert distance.last_cv() == pytest.approx(4, rel=1e-8)


@needs("ATV_BUILD_PATH", "ATV_BUILD_MD")
@pytest.mark.parametrize("grouped", [False, True])
def test_md_accumulates_walls(grouped):
    frame = _frame([17, 4], [[0, 0, 0], [3, 0, 0]])
    cv = atv.bias.DistanceCV(17, 4)
    md = atv.md.MD(units="real")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.5))
    windows = [
        atv.bias.HarmonicBias(cv, 2, lower=4),
        atv.bias.HarmonicBias(cv, 4, upper=2),
        atv.bias.HarmonicBias(cv, 2, lower=1, upper=4),
    ]
    if grouped:
        md.set_evaluator(atv.bias.HarmonicWindows(windows))
    else:
        for window in windows:
            md.set_evaluator(window)
    md.run(frame, 0)
    assert [w.last_bias_energy() for w in windows] == pytest.approx([1, 2, 0], rel=1e-8, abs=1e-10)
    # U=1+2, F_right=2-4, W_xx=3 F_right.
    assert frame.meta["energy"] == pytest.approx(3, rel=1e-8)
    np.testing.assert_allclose(frame["atoms"]["fx"], [2, -2], rtol=1e-8)
    np.testing.assert_allclose(frame.meta["stress"], [-6, 0, 0, 0, 0, 0], rtol=1e-8, atol=1e-10)


@needs("ATV_BUILD_PATH")
def test_signed_torsion_and_fitted_rmsd():
    tags = [17, 4, 81, 39]
    frame = _frame(tags, [[2, 3, 2], [2, 2, 2], [3, 2, 2], [3, 2, 1]])
    window = atv.bias.HarmonicBias(atv.bias.DihedralCV(*tags), 2, lower=pi / 2)
    atv.Evaluate(units="real").set_evaluator(window).run(frame)
    assert window.last_cv() == pytest.approx(-pi / 2, rel=1e-8)
    assert window.last_bias_energy() == pytest.approx(pi**2, rel=1e-8)

    # Doubling a 2 Å segment gives residuals of 1 Å after alignment.
    reference = _frame([17, 4], [[0, 0, 0], [2, 0, 0]])
    frame = _frame([4, 17], [[3, 6, 0], [3, 2, 0]])
    window = atv.bias.HarmonicBias(atv.bias.RmsdCV(reference), 2, upper=0.5)
    atv.Evaluate(units="real").set_evaluator(window).run(frame)
    assert window.last_cv() == pytest.approx(1, rel=1e-8)
    assert window.last_bias_energy() == pytest.approx(0.25, rel=1e-8)
    np.testing.assert_allclose(frame["atoms"]["fy"], [-0.5, 0.5], rtol=1e-8)
    np.testing.assert_allclose(frame.meta["stress"], [0, -2, 0, 0, 0, 0], rtol=1e-8, atol=1e-10)


@needs("ATV_BUILD_PATH")
def test_group_wraps_only_the_periodic_torsion_center():
    tags = [17, 4, 81, 39]
    frame = _frame(tags, [[2, 3, 2], [2, 2, 2], [3, 2, 2], [3, 2, 1]])
    cv = atv.bias.DihedralCV(*tags)
    point = atv.bias.HarmonicBias(cv, 2, center=pi, periodic=True)
    band = atv.bias.HarmonicBias(cv, 2, lower=pi / 2, upper=pi)
    with pytest.raises(TypeError):
        atv.bias.HarmonicBias(cv, 2, lower=pi / 2, periodic=True)
    group = atv.bias.HarmonicWindows([point, band])
    atv.Evaluate(units="real").set_evaluator(group).run(frame)
    # At -π/2 the nearest displacement is +π/2 and the lower wall gives -π.
    # The first arm points along +y about the x axis, so dφ/dz₁ = -1.
    assert point.periodic and not band.periodic
    assert point.last_cv() == band.last_cv() == pytest.approx(-pi / 2, rel=1e-8)
    assert point.last_bias_energy() == pytest.approx(pi**2 / 4, rel=1e-8)
    assert band.last_bias_energy() == pytest.approx(pi**2, rel=1e-8)
    assert frame.meta["energy"] == pytest.approx(5 * pi**2 / 4, rel=1e-8)
    assert frame["atoms"]["fz"][0] == pytest.approx(-pi, rel=1e-8)
