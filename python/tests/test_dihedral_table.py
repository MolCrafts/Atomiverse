"""Public Table dihedral construction and native component lifetime."""

import gc

import atomiverse as atv
import pytest
from atomiverse.driver import Evaluate
from atomiverse.potentials.dihedral import Table


def test_constructor_rejects_incomplete_tables():
    assert atv.potentials.dihedral.Table is Table
    with pytest.raises(ValueError, match="matching"):
        Table([[1, 2]], [], [[1, 2]], 5)


@pytest.mark.parametrize("spline", [False, True])
def test_set_evaluator_retains_temporary(bonded_frame, spline):
    driver = Evaluate(device="cpu", units="lj")
    driver.set_evaluator(Table([[0, 3.141592653589793]], [[3, 1]], [[]], 4, spline=spline))
    gc.collect()
    driver.run(bonded_frame)
    assert bonded_frame.meta["energy_dihedral"] == pytest.approx(2)
