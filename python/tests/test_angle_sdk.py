"""SDK angle namespace and native evaluator registration."""

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

from atomiverse import AngleSDK, Evaluate, MD
from atomiverse.potentials.angle import SDK


def test_constructor_checks_cross_entries():
    assert AngleSDK is SDK
    with pytest.raises(ValueError, match="unordered"):
        SDK([1], [1], {(0, 0): ("lj9_6", 1, 1), (1, 1): ("lj12_4", 1, 1)})


@pytest.mark.parametrize("driver", [Evaluate, MD])
def test_set_evaluator_accepts_typed_and_disabled_repulsion(driver):
    for angle in (
        SDK([1], [1], {(0, 0): ("lj12_5", 1, 1)}),
        SDK([1], [1], {}, repscale=[0]),
    ):
        sim = driver(device="cpu", units="lj")
        sim.set_evaluator(angle)
