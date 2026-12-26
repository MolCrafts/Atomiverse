"""Borrowed fixed LJ wall faces on the public drivers."""

import gc

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse import Evaluate
from atomiverse.md import MD, FixWallLJ93, FixWallLJ126
from atomiverse.md.integrator import VelocityVerlet

pytestmark = pytest.mark.parametrize("wall", [FixWallLJ93, FixWallLJ126])


def test_constructor(wall):
    with pytest.raises(ValueError, match="side"):
        wall(0, 0, 0, 1, 1, 3)
    with pytest.raises(ValueError, match="positive finite"):
        wall(0, -1, 0, 1, 1, 0)
    face = wall(axis=0, side=-1, wall_pos=-1, epsilon=1, sigma=1, cutoff=3)
    assert face.device == "cpu"
    assert face.last_reaction == 0
    with pytest.raises(AttributeError):
        face.last_reaction = 1


def test_evaluate_independent_reactions(wall, argon_frame):
    driver = Evaluate(units="lj")
    low = wall(0, -1, -1, 1, 1, 3)
    high = wall(0, 1, 4.4, 2, 1, 3)
    driver.set_evaluator(low)
    driver.set_evaluator(high)
    driver.set_evaluator(wall(1, -1, -1, 1, 1, 3))
    gc.collect()
    for _ in range(2):
        driver.run(argon_frame)
        atoms = argon_frame["atoms"]
        assert low.last_reaction != 0
        assert high.last_reaction == pytest.approx(-2 * low.last_reaction)
        assert sum(atoms["fx"]) == pytest.approx(
            -low.last_reaction - high.last_reaction
        )
        assert sum(atoms["fy"]) == pytest.approx(-low.last_reaction)


def test_evaluate_rejects_contact(wall, argon_frame):
    driver = Evaluate(units="lj")
    driver.set_evaluator(wall(0, -1, 0, 1, 1, 3))
    with pytest.raises(RuntimeError, match="on or inside"):
        driver.run(argon_frame)


def test_md_lists_supported_wall(wall):
    with pytest.raises(TypeError, match=wall.__name__):
        MD(units="lj").set_evaluator(object())


def test_md_borrows_and_freezes_registration(wall, argon_frame):
    driver = MD(units="lj")
    driver.set_integrator(VelocityVerlet(0.001))
    driver.set_evaluator(wall(0, -1, -1, 1, 1, 3))
    gc.collect()
    driver.run(argon_frame, 0)
    assert sum(argon_frame["atoms"]["fx"]) != 0
    with pytest.raises(RuntimeError, match="already run"):
        driver.set_evaluator(wall(1, -1, -1, 1, 1, 3))
