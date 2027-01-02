"""DFTB3 spin settings and Mulliken spin results."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _dftb3 import _molecule


def test_open_shell_threeob():
    se = atv.semiempirical
    frame = _molecule([8, 1], [[0.0, 0.0, 0.0], [0.98, 0.0, 0.0]])
    method = se.DFTB3(se.DftbSkSet.threeob, multiplicity=2)
    assert method.multiplicity == 2
    with pytest.raises(ValueError, match="set_spin"):
        method.calc_forces(frame)
    for resolved in (False, True):
        method.set_spin(se.kDftbSpinConstantsPbeHa, shell_resolved=resolved)
        assert method.shell_resolved_spin is resolved
        assert len(method.spin_w_ha) == len(se.kDftbSpinConstantsPbeHa)
        assert not method.last_mulliken_spin()
        force = method.calc_forces(frame)
        assert len(method.last_mulliken_spin()) == 2
        assert np.isfinite(method.last_e3())
        assert frame.meta["energy"] == method.last_energy()
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
        np.testing.assert_array_equal(np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"]), force)
    with pytest.raises(ValueError, match="3ob cluster"):
        se.DFTB3(se.DftbSkSet.threeob, boundary=se.DftbBoundary.lattice, multiplicity=2)
