"""Public Table bond construction and native component lifetime."""

import gc

import atomiverse as atv
import pytest
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.bond import Table


def test_constructor_rejects_incomplete_tables():
    assert atv.potentials.bond.Table is Table
    with pytest.raises(ValueError, match="matching"):
        Table([[1, 2]], [], [[1, 2]], 5)


@pytest.mark.parametrize("driver_type", [Evaluate, MD])
def test_set_evaluator_retains_temporary(driver_type, bonded_frame):
    driver = driver_type(device="cpu", units="lj")
    driver.set_evaluator(Table([[1, 2]], [[2, 1]], [[3, 1]], 5, fp=[None]))
    gc.collect()
    if driver_type is MD:
        driver.set_integrator(VelocityVerlet(0.001))
        driver.run(bonded_frame, 0)
    else:
        driver.run(bonded_frame)
    assert bonded_frame.meta["energy_bond"] == pytest.approx(2)
