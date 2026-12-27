"""DFTB2 molecular occupations, k mesh validation and periodic results."""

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


def test_gamma_tensor_shear(hydrogen):
    hydrogen["atoms"]["y"][1] = -0.4
    hydrogen["atoms"]["z"][1] = 0.2
    method = av.DFTB2(av.DftbSkSet.mio)
    stress = method.stress(hydrogen)
    assert abs(stress[0]) > 1e-6
    # The isolated bond virial is proportional to (1, -1/2, 1/4) outer itself.
    np.testing.assert_allclose(
        stress,
        stress[0] * np.array([1, 0.25, 0.0625, -0.5, 0.25, -0.125]),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_array_equal(stress, method.last_stress())


@pytest.mark.parametrize("sk", [av.DftbSkSet.mio, av.DftbSkSet.threeob])
def test_charged_cluster_retry_and_reuse(hydrogen, sk):
    atoms = hydrogen["atoms"]
    atoms["atomic_number"][0] = 8
    atoms["x"][1] = 0.98
    method = av.DFTB2(sk, charge=-1)
    method.boundary = av.DftbBoundary.cluster
    method.max_scc = 1
    with pytest.raises(RuntimeError, match="SCC did not converge"):
        method.run(hydrogen)
    method.max_scc = 100
    for z, length in [(8, 0.98), (6, 1.12)]:
        atoms = hydrogen["atoms"]
        atoms["atomic_number"][0] = z
        atoms["x"][1] = length
        forces = method.forces(hydrogen)
        assert sum(method.last_mulliken_dq()) == pytest.approx(1.0, abs=1e-10)
        fresh = av.DFTB2(sk, charge=-1)
        fresh.boundary = av.DftbBoundary.cluster
        np.testing.assert_allclose(forces, fresh.forces(hydrogen), atol=1e-10, rtol=0)
