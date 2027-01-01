"""DFTB3 Hubbard derivatives and choice of cubic terms."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _dftb3 import water as water


def test_run_requires_explicit_derivatives(water):
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
    with pytest.raises(ValueError, match="set_hubbard_derivatives"):
        method.calc_energy(water)


def test_third_order_choice(water):
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob)
    assert method.third_order == se.DftbThirdOrder.full
    method.set_third_order(se.DftbThirdOrder.diagonal)
    with pytest.raises(ValueError, match="set_hubbard_derivatives"):
        method.calc_forces(water)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    assert method.calc_forces(water).shape == (3, 3)
    assert method.third_order == se.DftbThirdOrder.diagonal
    assert method.hydrogen_damping == 4.0
    assert np.isfinite(method.last_e3())
    method.set_third_order(se.DftbThirdOrder.full)
    assert method.third_order == se.DftbThirdOrder.full
    with pytest.raises(ValueError, match="ThreeOb"):
        se.DFTB3(se.DftbSkSet.mio).set_third_order(se.DftbThirdOrder.diagonal)
