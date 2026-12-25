"""Public static RHF response on borrowed molpy frames."""

import numpy as np
import pytest
from test_scf import _HAS_HF, RHF, _h2o_libretexts_frame, _make_frame

pytestmark = pytest.mark.skipif(not _HAS_HF, reason="requires ATV_BUILD_HF")


def test_polarizability_owns_tensor_preserves_forces_and_writes_energy():
    frame = _make_frame(
        [8, 1, 1],
        [16, 1, 1],
        [(0, 0, 0.1173), (0, 0.7572, -0.4692), (0, -0.7572, -0.4692)],
    )
    for i, key in enumerate(("fx", "fy", "fz")):
        frame["atoms"].insert(key, np.arange(3, dtype=float) + i)
    method = RHF("STO-3G", tol=1e-12, max_iter=200)
    alpha = method.polarizability(frame)
    assert alpha.shape == (3, 3) and alpha.dtype == np.float64
    assert frame.meta["energy"] == pytest.approx(
        method.energy() * 27.211386245988, abs=1e-9
    )
    for i, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_array_equal(frame["atoms"][key], np.arange(3) + i)
    other = method.polarizability(_h2o_libretexts_frame())
    assert not np.shares_memory(alpha, other)
    # PySCF 2.14.0, regressions/scf/properties/REFERENCE.md, atomic units
    np.testing.assert_allclose(
        alpha, np.diag([0.04190863, 5.20973255, 2.12715820]), atol=1e-5, rtol=0
    )


def test_polarizability_rejects_failed_reference_and_empty_virtual_space():
    with pytest.raises(ValueError):
        RHF("unsupported")
    with pytest.raises(RuntimeError):
        RHF("STO-3G", max_iter=1).polarizability(_h2o_libretexts_frame())
    method = RHF("STO-3G")
    method.polarizability(_h2o_libretexts_frame())
    helium = _make_frame([2], [4], [(0, 0, 0)])
    helium.meta["energy"] = 42.0
    with pytest.raises(ValueError):
        method.polarizability(helium)
    assert helium.meta["energy"] == 42.0
    with pytest.raises((ValueError, RuntimeError)):
        method.polarizability(_make_frame([0], [1], [(0, 0, 0)]))


def test_cuda_polarizability_matches_cpu_on_rotated_water():
    from atomiverse import scf

    if "CudaRHF" not in scf.__all__:
        pytest.skip("requires CUDA HF")
    positions = [(0, 0, 0), (0.72, 0.56, 0.31), (-0.65, 0.46, -0.51)]
    frame = _make_frame([8, 1, 1], [16, 1, 1], positions)
    cpu = RHF("STO-3G", tol=1e-13, max_iter=200)
    # Energy convergence alone leaves the CPU orbitals too loose for CPHF.
    cpu.conv_tol_grad = 1e-11
    gpu = scf.CudaRHF("STO-3G", tol=1e-13, max_iter=200)
    expected = cpu.polarizability(frame)
    actual = gpu.polarizability(frame)
    assert gpu.last_scf_on_device()
    for axis, column in zip("xyz", zip(*positions)):
        np.testing.assert_array_equal(frame["atoms"][axis], column)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)
    assert frame.meta["energy"] == pytest.approx(
        gpu.energy() * 27.211386245988, abs=1e-9
    )
