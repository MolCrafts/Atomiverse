"""Public static RHF response on borrowed molpy frames."""

import numpy as np
import pytest
from test_scf import _HAS_HF, RHF, _h2o_libretexts_frame, _make_frame

pytestmark = pytest.mark.skipif(not _HAS_HF, reason="requires ATV_BUILD_HF")


@pytest.fixture(params=["RHF", "CudaRHF"])
def rhf(request):
    from atomiverse import scf

    if request.param == "CudaRHF" and "CudaRHF" not in scf.__all__:
        pytest.skip("requires CUDA HF")
    return getattr(scf, request.param)


def test_polarizability_owns_tensor_preserves_forces_and_writes_energy(rhf):
    frame = _make_frame(
        [8, 1, 1],
        [16, 1, 1],
        [(0, 0, 0.1173), (0, 0.7572, -0.4692), (0, -0.7572, -0.4692)],
    )
    for i, key in enumerate(("fx", "fy", "fz")):
        frame["atoms"].insert(key, np.arange(3, dtype=float) + i)
    method = rhf("STO-3G", tol=1e-12, max_iter=200)
    alpha = method.polarizability(frame)
    assert alpha.shape == (3, 3) and alpha.dtype == np.float64
    assert frame.meta["energy"] == pytest.approx(method.energy() * 27.211386245988, abs=1e-9)
    for i, key in enumerate(("fx", "fy", "fz")):
        np.testing.assert_array_equal(frame["atoms"][key], np.arange(3) + i)
    other = method.polarizability(_h2o_libretexts_frame())
    assert not np.shares_memory(alpha, other)
    # PySCF 2.14.0, atomic units
    np.testing.assert_allclose(alpha, np.diag([0.04190863, 5.20973255, 2.12715820]), atol=1e-5, rtol=0)


def test_polarizability_rejects_failed_reference_and_empty_virtual_space(rhf):
    with pytest.raises(ValueError, match="unknown basis set"):
        rhf("unsupported")
    method = rhf("STO-3G")
    expected = method.polarizability(_h2o_libretexts_frame())
    for solver, frame, error in (
        (rhf("STO-3G", max_iter=1), _h2o_libretexts_frame(), RuntimeError),
        (method, _make_frame([2], [4], [(0, 0, 0)]), ValueError),
    ):
        frame.meta["energy"] = 42.0
        frame.meta["step"] = 17
        for i, key in enumerate(("fx", "fy", "fz")):
            frame["atoms"].insert(key, np.full(len(frame["atoms"]["x"]), i + 0.5))
        columns = {
            key: np.array(frame["atoms"][key], copy=True)
            for key in ("x", "y", "z", "fx", "fy", "fz", "atomic_number", "mass")
        }
        box = np.array(frame.box.matrix, copy=True)
        with pytest.raises(error):
            solver.polarizability(frame)
        assert frame.meta["energy"] == 42.0
        assert frame.meta["step"] == 17
        assert frame.meta["units_style"] == "electronic"
        np.testing.assert_array_equal(frame.box.matrix, box)
        for key, before in columns.items():
            np.testing.assert_array_equal(frame["atoms"][key], before)
    with pytest.raises((ValueError, RuntimeError)):
        method.polarizability(_make_frame([0], [1], [(0, 0, 0)]))
    recovered = method.polarizability(_h2o_libretexts_frame())
    np.testing.assert_allclose(recovered, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("basis", ["STO-3G", "6-31G*", "def2-SVP"])
def test_cuda_polarizability_matches_cpu_on_rotated_water(basis):
    from atomiverse import scf

    if "CudaRHF" not in scf.__all__:
        pytest.skip("requires CUDA HF")
    positions = [(0, 0, 0), (0.72, 0.56, 0.31), (-0.65, 0.46, -0.51)]
    frame = _make_frame([8, 1, 1], [16, 1, 1], positions)
    cpu = RHF(basis, tol=1e-13, max_iter=200)
    # Energy convergence alone leaves the CPU orbitals too loose for CPHF.
    cpu.set_convergence(cpu.tol, residual=1e-11)
    gpu = scf.CudaRHF(basis, tol=1e-13, max_iter=200)
    expected = cpu.polarizability(frame)
    actual = gpu.polarizability(frame)
    assert gpu.last_scf_on_device()
    assert gpu.energy() == pytest.approx(cpu.energy(), rel=1e-9)
    for axis, column in zip("xyz", zip(*positions, strict=True), strict=True):
        np.testing.assert_array_equal(frame["atoms"][axis], column)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)
    assert frame.meta["energy"] == pytest.approx(gpu.energy() * 27.211386245988, abs=1e-9)


@pytest.mark.parametrize("waters", [8, 16])
def test_cuda_polarizability_converges_on_parallel_waters(waters):
    from atomiverse import scf

    if "CudaRHF" not in scf.__all__:
        pytest.skip("requires CUDA HF")
    positions = [
        (4.0 * i, y, z) for i in range(waters) for y, z in [(0, 0.1173), (0.7572, -0.4692), (-0.7572, -0.4692)]
    ]
    frame = _make_frame([8, 1, 1] * waters, [16, 1, 1] * waters, positions)
    cpu = RHF("STO-3G", tol=1e-14, max_iter=200)
    cpu.set_convergence(cpu.tol, residual=1e-11)
    gpu = scf.CudaRHF("STO-3G", tol=1e-14, max_iter=200)
    expected = cpu.polarizability(frame)
    actual = gpu.polarizability(frame)
    assert gpu.last_scf_on_device()
    assert gpu.energy() == pytest.approx(cpu.energy(), rel=1e-9)
    # Zero by symmetry off the diagonal, next to diagonal elements up to 82.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11)
