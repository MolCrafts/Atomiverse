"""DFTB2 k mesh validation and periodic result layout."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as av


@pytest.fixture
def hydrogen():
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.ones(2, dtype=np.uint32),
                "x": np.array([0.0, 0.8]),
                "y": np.zeros(2),
                "z": np.zeros(2),
            }
        }
    )
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "electronic"
    return frame


def test_invalid_subdivision(hydrogen):
    method = av.DFTB2(av.DftbSkSet.mio)
    method.k_mesh = (3, 0, 1)
    with pytest.raises(ValueError, match="k_mesh subdivision"):
        method.run(hydrogen)


def test_periodic_results(hydrogen):
    method = av.DFTB2(av.DftbSkSet.mio)
    method.k_mesh = (3, 1, 1)
    method.k_time_reversal = False
    assert method.forces(hydrogen).shape == (2, 3)
    stress = method.stress(hydrogen)
    assert len(stress) == 6
    np.testing.assert_array_equal(stress, method.last_stress())
