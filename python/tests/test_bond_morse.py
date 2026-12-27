"""Public Morse bond construction and native component lifetime."""

import gc
import math

import pytest
from atomiverse import BondMorse
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.bond import Morse
from test_pair_mirrors import DEVICES


def test_constructor_rejects_incomplete_tables():
    assert BondMorse is Morse
    with pytest.raises(ValueError, match="matching"):
        Morse(D0=[1], alpha=[], r0=[1])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("driver_type", [Evaluate, MD])
def test_set_evaluator_retains_temporary(device, driver_type, bonded_frame):
    driver = driver_type(device=device, units="lj")
    driver.set_evaluator(Morse(D0=[2], alpha=[math.log(2)], r0=[2]))
    gc.collect()
    if driver_type is MD:
        driver.set_integrator(VelocityVerlet(0.001))
        driver.run(bonded_frame, 0)
    else:
        driver.run(bonded_frame)
    assert bonded_frame.meta["energy_bond"] == pytest.approx(2)
