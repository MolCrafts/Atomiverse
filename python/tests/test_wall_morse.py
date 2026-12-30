"""Morse face registration and borrowed lifetime."""

import gc

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse import Evaluate
from atomiverse.md import FixWallMorse


def test_constructor():
    with pytest.raises(ValueError, match="r0"):
        FixWallMorse(0, -1, -1, 1, 1, -1, 3)
    wall = FixWallMorse(axis=0, side=-1, wall_pos=-1, epsilon=1, alpha=1, r0=2, cutoff=3)
    assert wall.device == "cpu"
    assert wall.last_reaction == 0
    with pytest.raises(AttributeError):
        wall.last_reaction = 1


def test_set_evaluator_retains_each_face(argon_frame):
    driver = Evaluate(units="lj")
    low = FixWallMorse(0, -1, -1, 1, 1, 2, 3)
    driver.set_evaluator(low)
    driver.set_evaluator(FixWallMorse(1, -1, -1, 1, 1, 2, 3))
    gc.collect()
    driver.run(argon_frame)
    assert low.last_reaction < 0
    for key in ("fx", "fy"):
        assert sum(argon_frame["atoms"][key]) == pytest.approx(-low.last_reaction)
