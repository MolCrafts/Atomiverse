"""Construction and native component dispatch for squared cosine angles."""

import pytest

import atomiverse as av
from atomiverse.driver import Evaluate
from atomiverse.md import MD


@pytest.mark.parametrize("driver", [Evaluate, MD])
def test_register_angle_cosine_squared(driver):
    sim = driver(device="cpu", units="metal")
    sim.set_evaluator(av.AngleCosineSquared(K=[0.7, 0.3], theta0=[1.0, 2.0]))


def test_reject_mismatched_tables():
    with pytest.raises(ValueError, match="equal nonzero length"):
        av.AngleCosineSquared([0.7], [])
