"""DFTB3 molecular charge and closed-shell validation."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _dftb3 import _molecule


def test_molecular_charge_and_closed_shell_errors():
    se = atv.semiempirical
    hydroxide = _molecule([8, 1], [[0.0, 0.0, 0.0], [0.98, 0.02, -0.03]])
    method = se.DFTB3(se.DftbSkSet.threeob, charge=-1)
    assert method.charge == -1
    assert method.boundary == se.DftbBoundary.cluster
    assert method.hubbard_du_ha == se.k3obHubbardDerivsHa
    forces = method.calc_forces(hydroxide)
    assert forces.shape == (2, 3)
    assert np.isfinite(hydroxide.meta["energy"])
    np.testing.assert_array_equal(hydroxide["atoms"]["charge"], method.last_charges())
    with pytest.raises(ValueError, match="even electron count"):
        se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.cluster, charge=2).calc_energy(hydroxide)
    with pytest.raises(ValueError, match="ThreeOb cluster"):
        se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice, charge=-1)
    with pytest.raises(TypeError):
        se.DFTB3(se.DftbSkSet.threeob, charge=-0.5)
