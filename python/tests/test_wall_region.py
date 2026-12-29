"""Fixed harmonic sphere and cylinder in run units."""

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
