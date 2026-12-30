"""Nonlinear spring energies, forces and virials in reduced units."""

import atomiverse as atv
import numpy as np
import pytest
from test_bond_harmonic_restrain import _chain


def test_evaluate_nonlinear_bond():
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.Nonlinear(epsilon=[3.5], r0=[1.25], lambda_=[0.75]))
    frame = _chain([(3, 4, 5), (4, 4, 5)], [0])
    driver.run(frame)
    assert frame.meta["energy"] == frame.meta["energy_bond"] == 0.4375
    np.testing.assert_array_equal(frame["atoms"]["fx"], [-3.9375, 3.9375])
    np.testing.assert_array_equal(frame.meta["stress"], [3.9375, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="positive lambda"):
        atv.potentials.bond.Nonlinear([3.5], [1.25], [0])


@pytest.mark.parametrize("name", ["epsilon", "r0", "lambda_"])
def test_coefficients_are_read_only(name):
    tables = {"epsilon": [-2.0, 3.5], "r0": [0.0, 1.25], "lambda_": [0.3, 0.75]}
    bond = atv.potentials.bond.Nonlinear(**tables)
    values = getattr(bond, name)
    assert values == tables[name]
    values[0] = 42.0
    assert getattr(bond, name) == tables[name]
    with pytest.raises(AttributeError):
        setattr(bond, name, values)
