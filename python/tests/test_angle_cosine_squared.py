"""Construction and native component dispatch for squared cosine angles."""

import pytest

import atomiverse as av
from atomiverse._binding import _cpp
from atomiverse.driver import Evaluate
from atomiverse.md import MD


@pytest.mark.parametrize("driver", [Evaluate, MD])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not hasattr(_cpp, "_CudaMD"), reason="needs ATV_BUILD_CUDA"
            ),
        ),
    ],
)
def test_register_angle_cosine_squared(driver, device):
    sim = driver(device=device, units="metal")
    sim.set_evaluator(av.AngleCosineSquared(K=[0.7, 0.3], theta0=[1.0, 2.0]))


def test_reject_mismatched_tables():
    with pytest.raises(ValueError, match="equal nonzero length"):
        av.AngleCosineSquared([0.7], [])
