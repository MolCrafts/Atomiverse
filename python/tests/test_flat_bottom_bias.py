"""Tagged flat-bottom and one-sided harmonic restraints."""

from math import pi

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
