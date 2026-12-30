"""Pinned restricted double well, in metal units."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_PATH", "ATV_BUILD_CLASS2")

import atomiverse as atv


def endpoint(x):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(32.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
    atoms.insert("fixed", np.array([0, 1, 1, 1], dtype=np.int32))
    atoms.insert("mass", np.ones(4))
    atoms.insert("type_id", np.ones(4, dtype=np.uint32))
    atoms.insert("x", np.array([8 + x, 4.0, 6.0, 10.0]))
    for key in "yz":
        atoms.insert(key, np.full(4, 8.0))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    bonds.insert("atomi", np.zeros(3, dtype=np.uint32))
    bonds.insert("atomj", np.arange(1, 4, dtype=np.uint32))
    bonds.insert("type_id", np.array([1, 2, 2], dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


def well():
    bond = atv.potentials.bond
    return bond.Class2([bond.Class2Coeff(1, 4, -2, 0, 1), bond.Class2Coeff(2, 2, 0.25, 0, 0)])


def test_string_run_preserves_physical_reactions():
    # V=(x²-1)²+(y-x)²/2 at y=0, shifted by -1. Stretches x,x,-x
    # give x⁴-3x²/2. At x=1/2 the mobile force is 1 and the two
    # quadratic anchors together carry the reaction x.
    string = atv.path.StringMethod(3, max_iter=1, f_tol=1e-10)
    string.set_evaluator(well())
    string.run(endpoint(0.25), endpoint(0.75))
    assert string.converged
    assert string.projected_force(1) == [0.0] * 12
    np.testing.assert_allclose(string.image(1)["atoms"]["fx"], [1, -1.5, 0.25, 0.25], atol=1e-14, rtol=0)
    assert string.energy(1) == pytest.approx(-5 / 16, abs=1e-14)


@pytest.mark.parametrize("climbing", [False, True])
def test_neb_run_projects_or_reverses_only_mobile_force(climbing):
    band = atv.path.NEB(endpoint(0.75), 3, 2.0, climbing=climbing, climb_after=0)
    band.set_evaluator(well())
    band.run(endpoint(0.25), 1)
    assert band.converged != climbing
    image = band.images[1]
    np.testing.assert_array_equal(image["atoms"]["x"], [8.5, 4, 6, 10])
    np.testing.assert_allclose(image["atoms"]["fx"], [-1 if climbing else 0, 0, 0, 0], rtol=0, atol=1e-14)
    assert image.meta["energy"] == pytest.approx(-5 / 16, abs=1e-14)


def test_string_run_matches_stationary_barrier():
    # Completing the square gives (x²-3/4)²-9/16.
    a = np.sqrt(3) / 2
    string = atv.path.StringMethod(9, max_iter=1, f_tol=1e-10)
    string.set_evaluator(well())
    string.run(endpoint(-a), endpoint(a))
    assert string.converged
    assert string.energy(0) == pytest.approx(-9 / 16, abs=1e-14)
    assert string.max_energy() == pytest.approx(0, abs=1e-14)
    assert string.max_energy() - string.energy(0) == pytest.approx(9 / 16, abs=1e-14)
    for i, sign in [(0, -1), (8, 1)]:
        assert sum(string.image(i)["atoms"]["fx"][2:]) == pytest.approx(sign * a, abs=1e-14)
