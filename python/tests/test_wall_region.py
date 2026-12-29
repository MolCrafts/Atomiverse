"""Fixed harmonic sphere and cylinder in run units."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as atv


def _frame(point, other):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(20.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
    atoms.insert("mass", np.ones(2))
    atoms.insert("group_mask", np.array([3, 1], dtype=np.uint64))
    for key, x in zip("xyz", point, strict=True):
        atoms.insert(key, np.array([x, other], dtype=float))
        atoms.insert("v" + key, np.zeros(2))
    frame["atoms"] = atoms
    return frame


# LAMMPS 2025-07-22 update 4, units lj, sphere or cylinder INF INF about
# (10,10,10), group selected id 1, wall/region harmonic 2.5 1 2, pair_style
# zero 2.5, run 0. f_w, f_w[1:3], gather_atoms f and trace(pressure NULL
# fix)*vol/|F| for active gaps. Opposite sides reverse every force.
@pytest.mark.parametrize("axis", [None, 0, 1, 2])
@pytest.mark.parametrize("side", ["in", "out"])
@pytest.mark.parametrize("gap,energy", [(0.5, 5.625), (1.0, 2.5), (2.0, 0.0), (2.5, 0.0)])
def test_evaluate_radial_contact(axis, side, gap, energy):
    point = [11, 8, 12] if axis is None else [13, 6]
    expected = [2.5, -5, 5] if axis is None else [4.5, -6]
    if axis is not None:
        point.insert(axis, 11.25)
        expected.insert(axis, 0)
    sign = -1 if side == "in" else 1
    radius = (3 if axis is None else 5) - sign * gap
    force = np.array(expected) * sign * {0.5: 1, 1.0: 2 / 3, 2.0: 0, 2.5: 0}[gap]
    frame = _frame(point, 18 if side == "in" else 10)
    wall = atv.md.FixWallRegion((10, 10, 10), radius, side, 2.5, 2, axis=axis, group_mask=2)
    driver = atv.Evaluate(units="lj")
    driver.set_evaluator(wall)
    driver.run(frame)
    assert wall.distance(point) == pytest.approx(gap, rel=1e-8)
    assert wall.last_energy == pytest.approx(energy, rel=1e-8, abs=1e-10)
    assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8, abs=1e-10)
    np.testing.assert_allclose(wall.last_reaction, -force, rtol=1e-8, atol=1e-10)
    for key, value in zip(("fx", "fy", "fz"), force, strict=True):
        np.testing.assert_allclose(frame["atoms"][key], [value, 0], rtol=1e-8, atol=1e-10)


def test_parameters_and_signed_distance():
    wall = atv.md.FixWallRegion((1, 2, 3), 4, "in", 5, 6, axis=1)
    assert tuple(wall.center) == (1, 2, 3)
    assert (wall.radius, wall.side, wall.epsilon, wall.cutoff, wall.axis) == (4, "in", 5, 6, 1)
    assert wall.device == "cpu"
    assert wall.group_mask is None
    assert wall.distance((1, 20, 3)) == 4
    assert wall.distance((6, -20, 3)) == -1
    assert wall.distance((5, 2, 3)) == 0
    with pytest.raises(ValueError, match="finite"):
        wall.distance((np.nan, 0, 0))
    assert wall.last_energy == 0
    assert tuple(wall.last_reaction) == (0, 0, 0)
    for key in ("last_energy", "last_reaction", "side", "axis", "group_mask"):
        with pytest.raises(AttributeError):
            setattr(wall, key, 1)


# LAMMPS 2025-07-22 update 4, same two-atom deck as above, cylinder z
# 10 10 4.5 INF INF side out, mass 1, zero velocity, fix nve, dt 0.001.
# gather_atoms x/v/f by tag, f_w and vol*c_pw (pressure NULL fix).
@pytest.mark.parametrize(
    "step,xy,vxy,fxy,energy,virial",
    [
        (0, [13, 6], [0, 0], [4.5, -6], 5.625, [1.35, 2.4, 0, -1.8, 0, 0]),
        (
            1,
            [13.00000225, 5.999997],
            [0.004499994375, -0.0059999925],
            [4.49998875, -5.999985],
            5.62497187503515,
            [1.35000674997469, 2.400011999955, 0, -1.80000899996625, 0, 0],
        ),
        (
            10,
            [13.000224990718896, 5.999700012374801],
            [0.04499623134374, -0.05999497512499],
            [4.498875046405496, -5.998500061874022],
            5.622187967547272,
            [1.3506747190525683, 2.4011995005379205, 0, -1.8008996254034324, 0, 0],
        ),
    ],
)
def test_verlet_by_tag(step, xy, vxy, fxy, energy, virial):
    frame = _frame((13, 6, 11.25), 10)
    wall = atv.md.FixWallRegion((10, 10, 10), 4.5, "out", 2.5, 2, axis=2, group_mask=2)
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    md.set_evaluator(wall)
    md.run(frame, step)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["tag"][order], [1, 2])
    for prefix, first, other in [("", [*xy, 11.25], [10] * 3), ("v", [*vxy, 0], [0] * 3), ("f", [*fxy, 0], [0] * 3)]:
        values = np.column_stack([atoms[prefix + k] for k in "xyz"])[order]
        np.testing.assert_allclose(values, [first, other], rtol=1e-8, atol=1e-10)
        if prefix == "f":
            np.testing.assert_allclose(wall.last_reaction, -values.sum(axis=0), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=1e-10)
    assert wall.last_energy == pytest.approx(energy, rel=1e-8)


def test_verlet_refreshes_group_before_next_half_kick():
    frame = _frame((11.5, 10, 10), 10)
    frame["atoms"]["x"][1] = 8.5
    wall = atv.md.FixWallRegion((10, 10, 10), 2, "in", 1, 1, group_mask=2)
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.25))
    md.set_evaluator(wall)
    md.run(frame, 1)
    np.testing.assert_allclose(wall.last_reaction, [0.9375, 0, 0], rtol=1e-8, atol=1e-10)

    atoms = frame["atoms"]
    atoms["group_mask"][np.argsort(atoms["tag"])] = [1, 3]
    md.run(frame, 1)
    # At gap 1/2, |F| = 2(1 - d) = 1. The first drift is dt²/2 = 1/32,
    # leaving |F| = 15/16. Once released, tag 1 coasts at -(1 + 15/16) dt/2.
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_allclose(atoms["x"][order], [11.408203125, 8.53125], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(atoms["vx"][order], [-0.2421875, 0.2421875], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(wall.last_reaction, [-0.9375, 0, 0], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("driver_type", [atv.Evaluate, atv.md.MD])
def test_set_evaluator_keeps_temporary_wall_alive(driver_type):
    frame = _frame((11, 8, 12), 18)
    driver = driver_type(units="lj")
    driver.set_evaluator(atv.md.FixWallRegion((10, 10, 10), 3.5, "in", 2.5, 2, group_mask=2))
    gc.collect()
    if driver_type is atv.md.MD:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.run(frame, 0)
    else:
        driver.run(frame)
    assert frame.meta["energy"] == pytest.approx(5.625, rel=1e-8)
