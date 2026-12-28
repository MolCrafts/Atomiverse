"""Local umbrella registration and the positive projection branch."""

import math

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS", "ATV_BUILD_MD")

import atomiverse as av
from atomiverse.md import MD
from atomiverse.potentials.improper import Umbrella


@pytest.mark.parametrize("use_md", [False, True])
def test_run_ordered_umbrella(bonded_frame, use_md):
    assert av.ImproperUmbrella is Umbrella
    driver = MD(units="lj", dt=0.001) if use_md else av.Evaluate(units="lj")
    driver.set_evaluator(Umbrella(K=[1.5], w0=[0.0]))
    if use_md:
        driver.run(bonded_frame, 0)
    else:
        driver.run(bonded_frame)
    expected = 1.5 * (1 + math.sqrt(2 / 3))
    assert bonded_frame.meta["energy"] == pytest.approx(expected)
    assert bonded_frame.meta["energy_improper"] == pytest.approx(expected)
