"""Molecular natural populations across the molpy Frame boundary."""

import molpy
import numpy as np
import pytest
from _precision import tolerance
from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(not extension_available() or not hasattr(_cpp, "RHF"), reason="requires HF")


@pytest.fixture
def oh():
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(40.0)
    frame.meta["units_style"] = "electronic"
    frame["atoms"] = molpy.Block(
        {
            "x": np.zeros(2),
            "y": np.zeros(2),
            "z": np.array([0.0, 0.96966]),
            "mass": np.array([15.999, 1.008]),
            "atomic_number": np.array([8, 1], dtype=np.uint32),
            "fx": np.array([1.0, -1.0]),
        }
    )
    return frame


@pytest.mark.parametrize(
    "prefix",
    ["", "Cuda"] if extension_available() and hasattr(_cpp, "CudaUHF") else [""],
)
def test_npa_replaces_scalar_outputs_and_preserves_forces(oh, prefix):
    from atomiverse import scf

    for method, totals in (
        (getattr(scf, prefix + "UHF")("STO-3G", 5, 4, tol=1e-12), (9, 0, 1)),
        (getattr(scf, prefix + "RHF")("STO-3G", charge=-1, tol=1e-12), (10, -1, 0)),
    ):
        if not prefix and totals[2] == 0:
            assert method.density_tol is None
            method.set_convergence(method.tol, density=1e-12)
            assert method.density_tol == 1e-12
        assert method.npa(oh) is None
        for name, total in zip(("population", "charge", "spin"), totals, strict=True):
            values = oh["atoms"]["npa_" + name]
            assert values.shape == (2,)
            assert values.dtype == np.float64
            assert values.sum() == pytest.approx(total, abs=1e-10)
        np.testing.assert_array_equal(oh["atoms"]["fx"], [1.0, -1.0])


@pytest.mark.skipif(not extension_available() or not hasattr(_cpp, "CudaUHF"), reason="requires CUDA HF")
def test_npa_cuda_matches_cpu_per_atom(oh):
    from atomiverse.scf import UHF, CudaUHF

    cpu = UHF("STO-3G", 5, 4, tol=1e-12, max_iter=200)
    cpu.set_init_guess("minao")
    cpu.set_convergence(cpu.tol, residual=1e-11)
    gpu = CudaUHF("STO-3G", 5, 4, tol=1e-12, max_iter=200)
    device_frame = oh.copy()
    cpu.npa(oh)
    gpu.npa(device_frame)
    assert cpu.converged() and gpu.converged()
    # A rounded bond length moves less than one electron per Å.
    atol = tolerance("cuda", 0.0, 0.96966, "integration")
    for column in ("npa_population", "npa_charge", "npa_spin"):
        np.testing.assert_allclose(device_frame["atoms"][column], oh["atoms"][column], rtol=1e-9, atol=atol)


def test_npa_failure_preserves_previous_results(oh):
    from atomiverse.scf import UHF

    method = UHF("STO-3G", 5, 4)
    method.npa(oh)
    spin = oh["atoms"]["npa_spin"].copy()
    oh["atoms"].insert("unknown", np.zeros(2))
    with pytest.raises(RuntimeError, match="unsupported column"):
        method.npa(oh)
    np.testing.assert_array_equal(oh["atoms"]["npa_spin"], spin)
    with pytest.raises(RuntimeError):
        method.spin_square()
