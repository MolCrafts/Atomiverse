"""Public Table dihedral construction and native component lifetime."""

import gc

import pytest
import atomiverse as atv
from atomiverse.driver import Evaluate
from atomiverse.md import MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.potentials.dihedral import Table


def test_constructor_rejects_incomplete_tables():
    assert atv.potentials.dihedral.Table is Table
    with pytest.raises(ValueError, match="matching"):
        Table([[1, 2]], [], [[1, 2]], 5)


@pytest.mark.parametrize("driver_type", [Evaluate, MD])
@pytest.mark.parametrize("spline", [False, True])
def test_set_evaluator_retains_temporary(driver_type, bonded_frame, spline):
    driver = driver_type(device="cpu", units="lj")
    driver.set_evaluator(
        Table([[0, 3.141592653589793]], [[3, 1]], [[]], 4, spline=spline)
    )
    gc.collect()
    if driver_type is MD:
        driver.set_integrator(VelocityVerlet(0.001))
        driver.run(bonded_frame, 0)
    else:
        driver.run(bonded_frame)
    assert bonded_frame.meta["energy_dihedral"] == pytest.approx(2)
