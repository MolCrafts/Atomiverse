"""DFTB3 spin settings and Mulliken spin results."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _dftb3 import _molecule


@pytest.mark.parametrize("temperature", [None, 0, 300, 10000])
def test_open_shell_threeob(temperature):
    se = atv.semiempirical
    frame = _molecule([8, 1], [[0.0, 0.0, 0.0], [0.98, 0.0, 0.0]])
    options = {} if temperature is None else {"electronic_temperature": temperature}
    method = se.DFTB3(se.DftbSkSet.threeob, multiplicity=2, **options)
    assert method.electronic_temperature == (temperature or 0)
    assert method.multiplicity == 2
    assert method.last_electron_count() == 0
    with pytest.raises(ValueError, match="set_spin"):
        method.calc_forces(frame)
    for resolved in (False, True):
        method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=resolved)
        assert method.shell_resolved_spin is resolved
        assert len(method.spin_w_ha) == len(se.kDftbSpinConstantsPbeHa)
        assert not method.last_mulliken_spin()
        assert not method.last_occupations().size
        assert np.isnan(method.last_internal_energy())
        force = method.calc_forces(frame)
        assert method.last_electron_count() > 0
        assert len(method.last_mulliken_spin()) == 2
        alpha, beta = np.split(method.last_occupations(), 2)
        assert alpha.shape == beta.shape == (5,)
        assert method.last_electron_count() == pytest.approx(alpha.sum() + beta.sum())
        assert np.isfinite(method.last_internal_energy())
        assert np.isfinite(method.last_entropy())
        assert np.isfinite(method.last_e3())
        assert frame.meta["energy"] == method.last_energy()
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
        np.testing.assert_array_equal(np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]), force)
    with pytest.raises(RuntimeError, match="multiplicity"):
        method.calc_energy(_molecule([1, 1], [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]))
    assert method.last_electron_count() == 0
    with pytest.raises(ValueError, match="electronic_temperature"):
        se.DFTB3(se.DftbSkSet.threeob, multiplicity=2, electronic_temperature=-1)
    with pytest.raises(ValueError, match="3ob cluster"):
        se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice, multiplicity=2)
