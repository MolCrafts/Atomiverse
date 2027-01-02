"""DFTB3 Fermi filling and constructor overloads."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _dftb3 import _molecule


def test_thermal_cluster():
    se = atv.semiempirical
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0]])
    frame.meta["units_style"] = "real"
    method = se.DFTB3(se.DftbSkSet.threeob, electronic_temperature=300)
    assert method.electronic_temperature == 300
    assert method.calc_forces(frame).shape == (2, 3)
    assert method.last_occupations().shape == (2,)
    assert method.last_electron_count() == pytest.approx(method.last_occupations().sum())
    assert method.last_entropy() > 0
    assert method.last_internal_energy() > method.last_energy() == pytest.approx(frame.meta["energy"])
    with pytest.raises(ValueError, match="zero electronic temperature"):
        method.td_casida(frame, 1)
    cold = se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.cluster, electronic_temperature=0.0)
    cold.calc_energy(frame)
    assert cold.last_internal_energy() == cold.last_energy()
    for invalid in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="electronic_temperature"):
            se.DFTB3(se.DftbSkSet.threeob, electronic_temperature=invalid)


@pytest.mark.parametrize("explicit_boundary", [False, True])
def test_temperature_is_keyword_only_and_distinct_from_charge(explicit_boundary):
    se = atv.semiempirical
    args = (se.DftbSkSet.threeob, se.DftbBoundary.cluster) if explicit_boundary else (se.DftbSkSet.threeob,)
    assert se.DFTB3(*args, 0).hubbard_du_ha is None
    assert se.DFTB3(*args, -1, 2).charge == -1
    cold = se.DFTB3(*args, electronic_temperature=0)
    assert cold.hubbard_du_ha == se.k3obHubbardDerivsHa
    assert cold.charge == 0
    with pytest.raises(TypeError):
        se.DFTB3(*args, 0.5)
